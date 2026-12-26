"""End-to-end pipeline. Stages separated (V4): selection CV -> calibration CV
-> validation budget matching -> final test (once)."""
import json, os, sqlite3, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import ROOT, TRAIN_END, VAL_END, N_WEEKS, H_MAX, SEED
from src import data as D
from src.forecast import METHODS, forecast_all, stat_forecast, lgbm_forecast, wape, bias
from src.simulate import simulate

CACHE = os.environ.get('RDP_CACHE', os.path.join(ROOT, 'data', 'cache'))
OUT = os.path.join(ROOT, 'outputs'); os.makedirs(OUT, exist_ok=True)
ASSETS = os.path.join(ROOT, 'assets'); os.makedirs(ASSETS, exist_ok=True)
rng = np.random.default_rng(SEED)

def q_of(pool, alpha):
    return float(np.quantile(pool, alpha)) if len(pool) else 0.0

def main():
    audit, pos = D.build(CACHE)
    skus, P, adj = D.weekly_matrices(pos)   # P = gross positive demand by purchase week
    R_all = D.returns_matrix(P.shape, adj)  # paired cancellations by CANCEL week (as-of replay)
    prices_all = D.reference_prices(pos, skus)
    # Main universe + ABC/XYZ/pattern frozen at train end (end of week 77);
    # legitimate for validation/test. Early selection/calibration origins
    # re-derive eligibility/pattern as-of each origin (classify_asof) so no
    # post-origin classification information enters method choice.
    cls = D.select_and_classify(D.asof_history(P, adj, TRAIN_END - 1), prices_all)
    main_mask = cls['main']
    idx = np.where(main_mask)[0]
    audit['sku_total'] = int(len(skus)); audit['sku_eligible'] = int(cls['eligible'].sum())
    audit['sku_dormant'] = int(cls['dormant'].sum()); audit['sku_watch'] = int(cls['watch'].sum())
    audit['sku_main'] = int(main_mask.sum())
    audit['sales_coverage_main'] = float(cls['sales_train'][main_mask].sum() / max(cls['sales_train'].sum(), 1e-9))
    # restrict to main SKUs. G = gross demand (inventory replay outflow),
    # R = cancellation returns (replay inflow in cancel week). The ex-post
    # final_series (cancellations deducted from purchase week) is NOT used
    # for simulation or labels any more.
    G = P[idx]; R = R_all[idx]; prices = prices_all[idx]
    events = D.cancellation_events(adj, idx)
    patterns = ('Smooth', 'Erratic', 'Intermittent', 'Lumpy')
    train_hist = D.asof_history(P, adj, TRAIN_END - 1)[idx]
    abc = cls['abc'][idx]; xyz = cls['xyz'][idx]; pattern = cls['pattern'][idx]
    def origin_scale(hist, fc_H, H=5):
        return np.maximum(0.5*hist[:, -13:].mean(axis=1)+0.5*(fc_H/H), 0.25)
    scale = origin_scale(train_hist, train_hist[:, TRAIN_END-5:TRAIN_END].sum(axis=1))
    n = len(idx)
    print(f"main SKUs={n} audit dup={audit['cross_sheet_dup_removed']} paired={audit['paired_cancellations']}", flush=True)

    _hist_cache = {}
    def hist_at(origin):
        if origin not in _hist_cache:
            _hist_cache[origin] = D.asof_history(P, adj, origin)[idx]
        return _hist_cache[origin]
    def early_sample(o):
        prices_o = D.reference_prices_asof(pos, skus, o)
        return D.origin_universe(P, adj, prices_o, o)

    # In-memory only. Old disk caches were keyed by date, not population.
    _fc_cache = {}
    def get_fc(origin, methods):
        if origin not in _fc_cache:
            _fc_cache[origin] = {}
        by_method = _fc_cache[origin]
        missing = [m for m in methods if m not in by_method]
        if missing:
            by_method.update(forecast_all(hist_at(origin), missing))
        return by_method

    # ---- Stage 1: model selection CV (origins covering 2010Q4 targets) ----
    sel_origins = [52,54,56,58,60]
    sel_tot = {m: [0.0, 0.0] for m in METHODS}  # abs err, actual (origin-eligible SKUs only)
    pat_err = {p: {m: [0.0, 0.0] for m in METHODS} for p in patterns}
    sel_origin_counts = {}
    for o in sel_origins:
        rows_o, hist, pattern_o = early_sample(o)
        fc = forecast_all(hist, METHODS)
        act = D.asof_net_slice(P, adj, o, 5)[rows_o]
        sel_origin_counts[str(o)] = {'eligible_main_skus': len(rows_o),
            'pattern_counts': {p: int((pattern_o == p).sum()) for p in np.unique(pattern_o)}}
        for m in METHODS:
            sel_tot[m][0] += np.abs(fc[m][:, :5] - act).sum()
            sel_tot[m][1] += act.sum()
            for p in pat_err:
                mask = pattern_o == p
                pat_err[p][m][0] += np.abs(fc[m][mask, :5] - act[mask]).sum()
                pat_err[p][m][1] += act[mask].sum()
        print('sel origin', o, 'eligible', len(rows_o), flush=True)
    sel_wape = {m: float(sel_tot[m][0] / max(sel_tot[m][1], 1e-9)) for m in METHODS}
    chosen = {}
    for p, d in pat_err.items():
        chosen[p] = (min(METHODS, key=lambda m: d[m][0] / d[m][1])
                     if d[METHODS[0]][1] else 'lgbm_global')
    print('chosen per pattern', chosen, flush=True)

    def tiered_forecast(hist, fc_all=None, pattern_vec=None):
        pv = pattern if pattern_vec is None else pattern_vec
        out = np.zeros((len(hist), H_MAX))
        for p in np.unique(pv):
            mask = pv == p; m = chosen[p]
            src = fc_all[m] if fc_all is not None else (lgbm_forecast(hist) if m == 'lgbm_global' else stat_forecast(hist, m))
            out[mask] = src[mask]
        return out

    # ---- Stage 2: calibration CV (disjoint origins, OOS residuals) ----
    cal_origins = [66,68,70,72]
    resid = {'unified': {}, 'tiered': {}}  # H -> standardized E_H pooled by pattern
    for H in (2, 3, 5):
        resid['unified'][H] = {p: [] for p in patterns}
        resid['tiered'][H] = {p: [] for p in patterns}
    cal_origin_counts = {}
    for o in cal_origins:
        rows_o, hist, pattern_o = early_sample(o)
        fc = forecast_all(hist, METHODS)
        cal_origin_counts[str(o)] = {'eligible_main_skus': len(rows_o)}
        uni = fc['lgbm_global']; tie = tiered_forecast(hist, fc, pattern_vec=pattern_o)
        for H in (2, 3, 5):
            # protection-period net outflow actually replayed in simulation:
            # gross demand in horizon minus cancellations returning in horizon
            act_cum = (P[rows_o, o+1:o+1+H] - R_all[rows_o, o+1:o+1+H]).sum(axis=1)
            for name, f in (('unified', uni), ('tiered', tie)):
                e = (act_cum - f[:, :H].sum(axis=1)) / origin_scale(hist, f[:, :H].sum(axis=1), H)
                for p in patterns:
                    resid[name][H][p].extend(e[pattern_o == p].tolist())
        print('cal origin', o, 'eligible', len(rows_o), flush=True)
    resid_pool = {name: {H: {p: np.array(v) for p, v in d.items()} for H, d in hd.items()}
                  for name, hd in resid.items()}

    def safety_stock(kind, alpha_vec, H=5, weeks=None, origin=None):
        def one(sc):
            ss = np.zeros(n)
            for p in patterns:
                mask = pattern == p; pool = resid_pool[kind][H][p]
                # vectorised quantile (identical values to per-SKU q_of,
                # one sort per pattern instead of one per SKU)
                ss[mask] = sc[mask] * (np.quantile(pool, alpha_vec[mask]) if len(pool) else 0.0)
            return np.maximum(ss, 0)
        if weeks is not None:
            return np.column_stack([one(origin_scale(hist_at(min(w,102)), sim_fc[kind][min(w,102)][:, :H].sum(axis=1), H)) for w in weeks])
        o = 90 if origin is None else origin
        return one(origin_scale(hist_at(o), sim_fc[kind][o][:, :H].sum(axis=1), H))

    # ---- Forecast evaluation: validation + test origins (complete H=5) ----
    eval_res = {}
    for split, origins in (('validation', list(range(77, 86))), ('test', list(range(90, 99)))):
        preds = {'unified': [], 'tiered': [], 'seasonal_naive': [], 'ma4': []}; acts = []
        for o in origins:
            hist = hist_at(o); fc = get_fc(o, ['seasonal_naive','ma4','lgbm_global'])
            # tiered needs chosen methods only
            tie = np.zeros((n, H_MAX))
            for p in patterns:
                mask = pattern == p; m = chosen[p]
                src = fc[m] if m in fc else stat_forecast(hist, m)
                tie[mask] = src[mask]
            preds['unified'].append(fc['lgbm_global'][:, :5]); preds['tiered'].append(tie[:, :5])
            preds['seasonal_naive'].append(fc['seasonal_naive'][:, :5]); preds['ma4'].append(fc['ma4'][:, :5])
            acts.append(D.asof_net_slice(P, adj, o, 5)[idx])
            print(split, 'origin', o, flush=True)
        act = np.vstack([a.ravel() for a in acts])
        eval_res[split] = {}
        base = wape(np.vstack([p.ravel() for p in preds['seasonal_naive']]), act)
        for k, v in preds.items():
            pv = np.vstack([p.ravel() for p in v])
            eval_res[split][k] = {'wape': wape(pv, act), 'bias': bias(pv, act),
                                  'mae': float(np.abs(pv-act).mean()), 'fva_vs_seasonal_naive': float(base - wape(pv, act))}
        # by pattern (test)
        if split == 'test':
            eval_res['test_by_pattern'] = {}
            act2 = np.stack(acts)  # origins, n, 5
            for p in patterns:
                mask = pattern == p
                eval_res['test_by_pattern'][p] = {
                    k: wape(np.stack(preds[k])[:, mask, :].ravel(), act2[:, mask, :].ravel())
                    for k in ('unified','tiered','seasonal_naive')}

    # ---- Simulation forecasts: origins 77..102 ----
    sim_fc = {'unified': {}, 'tiered': {}}
    for o in range(77, 103):
        hist = hist_at(o)
        uni = get_fc(o, ['lgbm_global'])['lgbm_global']
        tie = np.zeros((n, H_MAX))
        for p in patterns:
            mask = pattern == p; m = chosen[p]
            src = uni if m == 'lgbm_global' else stat_forecast(hist, m)
            tie[mask] = src[mask]
        sim_fc['unified'][o] = uni; sim_fc['tiered'][o] = tie
        print('sim fc origin', o, flush=True)

    def cum_matrix(kind, weeks, H=5):
        # columns aligned to sim weeks; order at end of week w uses origin w
        return np.column_stack([sim_fc[kind][min(w,102)][:, :H].sum(axis=1) for w in weeks])

    val_weeks = list(range(TRAIN_END, VAL_END)); test_weeks = list(range(VAL_END, N_WEEKS))
    offsets_abc = np.array([0.03 if a == 'A' else (0.0 if a == 'B' else -0.05) for a in abc])
    offsets_xyz = np.array([0.01 if x == 'X' else (0.0 if x == 'Y' else -0.02) for x in xyz])

    def run_strategy(kind, alpha_vec, H=5, lt=4, lt_cv=0.0, seed=SEED):
        ss = safety_stock(kind, alpha_vec, H, weeks=val_weeks+test_weeks)
        val = simulate(G[:, val_weeks], cum_matrix(kind, val_weeks, H), ss[:, :len(val_weeks)], prices,
                       lt_mean=lt, lt_cv=lt_cv, seed=seed, metric_start=4, order_last_week=True, init_cum_forecast=sim_fc[kind][77][:, :H].sum(axis=1),
                       return_events=events, week_start=TRAIN_END, init_safety_stock=safety_stock(kind, alpha_vec, H, origin=77))
        # carry state: pipeline keys are relative to val start; shift to test frame
        pipe = {k - len(val_weeks): v for k, v in val['end_pipeline'].items() if k >= len(val_weeks)}
        # orders arriving during test from validation orders: keys<0 in test frame = arrival week offset
        pipe = {k: v for k, v in pipe.items()}
        test = simulate(G[:, test_weeks], cum_matrix(kind, test_weeks, H), ss[:, len(val_weeks):], prices,
                        lt_mean=lt, lt_cv=lt_cv, seed=seed+1,
                        init_oh=val['end_oh'], init_pipeline=pipe, return_events=events, week_start=VAL_END,
                        prior_fill_rates=val['fill_rates'])
        return val, test, ss

    # reference budget: A uniform 95% validation avg inventory amount
    alpha_uniform = np.full(n, 0.95)
    valA, testA, ssA = run_strategy('unified', alpha_uniform)
    ref_budget = valA['avg_inventory_amount']
    print('ref budget', ref_budget, flush=True)

    def match_budget(kind, offsets):
        best = None
        for delta in np.arange(-0.08, 0.0801, 0.002):
            alpha = np.clip(0.95 + delta + offsets, 0.50, 0.995)
            ss = safety_stock(kind, alpha, weeks=val_weeks)
            val = simulate(G[:, val_weeks], cum_matrix(kind, val_weeks), ss, prices, metric_start=4, order_last_week=True, init_cum_forecast=sim_fc[kind][77][:, :5].sum(axis=1), return_events=events, week_start=TRAIN_END, init_safety_stock=safety_stock(kind, alpha, origin=77))
            diff = abs(val['avg_inventory_amount'] - ref_budget) / ref_budget
            if best is None or diff < best[0]:
                best = (diff, float(delta), alpha)
        return best  # diff, delta, alpha

    strategies = {}
    def clean(m):
        return {k: v for k, v in m.items() if not isinstance(v, np.ndarray) and k not in ('end_oh','end_pipeline','order_log','last_order')}
    strategies['A_unified_uniform'] = {'val': clean(valA), 'test': clean(testA), 'delta': 0.0}
    raw = {'A_unified_uniform': testA}
    for name, kind, offsets in [
            ('B_tiered_uniform', 'tiered', np.zeros(n)),
            ('C_unified_tieredABCXYZ', 'unified', offsets_abc + offsets_xyz),
            ('D_tiered_tieredABCXYZ', 'tiered', offsets_abc + offsets_xyz),
            ('C_unified_tieredABC', 'unified', offsets_abc),
            ('D_tiered_tieredABC', 'tiered', offsets_abc)]:
        if offsets is None:
            alpha = alpha_uniform; delta = 0.0; bdiff = None
        else:
            bdiff, delta, alpha = match_budget(kind, offsets)
        val, test, ss = run_strategy(kind, alpha)
        strategies[name] = {'val': clean(val), 'test': clean(test), 'delta_alpha': float(delta),
                            'val_budget_diff_pct': (float(bdiff*100) if bdiff is not None else None),
                            'test_budget_vs_A_pct': float((test['avg_inventory_amount']/testA['avg_inventory_amount']-1)*100)}
        raw[name] = test
        print(name, 'test fill', test['fill_rate_units'], 'inv amt', test['avg_inventory_amount'], flush=True)
    strategies['A_unified_uniform']['test_budget_vs_A_pct'] = 0.0

    # A-class / C-class fill for D vs A
    def class_fill(test, cls_letter):
        mask = abc == cls_letter
        d = test['per_sku_demand'][mask].sum(); f = test['per_sku_filled'][mask].sum()
        return float(f/d) if d else float('nan')
    def class_fill_amt(test, c):
        mask = abc == c
        d = (test['per_sku_demand'][mask]*prices[mask]).sum(); f = (test['per_sku_filled'][mask]*prices[mask]).sum()
        return float(f/d) if d else float('nan')
    class_fills = {name: {c: {'fill_units': class_fill(raw[name], c), 'fill_amount': class_fill_amt(raw[name], c)} for c in 'ABC'} for name in raw}

    # paired SKU bootstrap (stratified by ABC) D vs A fill-rate diff
    diffs = []
    for _ in range(500):
        num_a = den_a = num_d = den_d = 0.0
        for c in 'ABC':
            ii = np.where(abc == c)[0]
            samp = rng.choice(ii, size=len(ii), replace=True)
            den_a += raw['A_unified_uniform']['per_sku_demand'][samp].sum()
            num_a += raw['A_unified_uniform']['per_sku_filled'][samp].sum()
            den_d += raw['D_tiered_tieredABCXYZ']['per_sku_demand'][samp].sum()
            num_d += raw['D_tiered_tieredABCXYZ']['per_sku_filled'][samp].sum()
        diffs.append(num_d/den_d - num_a/den_a)
    boot = {'D_minus_A_fill_mean': float(np.mean(diffs)),
            'ci95': [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]}

    # sensitivity: LT, lt_cv, alpha (A and D-alpha approx via uniform/tiered offsets matched delta)
    sens = {}
    d_alpha = np.clip(0.95 + strategies['D_tiered_tieredABCXYZ']['delta_alpha'] + offsets_abc + offsets_xyz, .5, .995)
    for lt, H in ((1,2),(2,3),(4,5)):
        _, t, _ = run_strategy('tiered', d_alpha, H=H, lt=lt)
        sens[f'D_LT{lt}'] = clean(t)
    for cv in (0.3, 0.5):
        _, t, _ = run_strategy('tiered', d_alpha, lt_cv=cv)
        sens[f'D_LTcv{cv}'] = clean(t)
    tradeoff = {}
    for a in (0.90, 0.95, 0.975, 0.99):
        ss = safety_stock('unified', np.full(n, a))
        _, t, _ = run_strategy('unified', np.full(n, a))
        tradeoff[str(a)] = {'ss_amount': float((ss*prices).sum()), 'test': clean(t),
                            'exploratory': a == 0.99}

    # classification summary
    nine = {}
    for a in 'ABC':
        for x in 'XYZ':
            mask = (abc == a) & (xyz == x)
            nine[a+x] = {'skus': int(mask.sum()),
                         'sales_share': float(cls['sales_train'][idx][mask].sum()/cls['sales_train'][idx].sum())}
    pat_summary = {p: int((pattern == p).sum()) for p in patterns}

    # ---- Replenishment table: D-strategy order decision at end of week 90
    # (last validation week / test start). Use the PRE-ORDER snapshot recorded
    # by the simulator at that review. (Previously the table recomputed the
    # suggested qty from the POST-order inventory position, which the order
    # had just raised to target S, so all 2,585 rows were identically 0.)
    ssD = safety_stock('tiered', d_alpha)
    fc90 = sim_fc['tiered'][90][:, :5].sum(axis=1)
    S = np.maximum(fc90 + ssD, 0)
    _valD, _testD, _ssD2 = run_strategy('tiered', d_alpha)
    snap = _valD['last_order']
    assert snap['t'] == len(val_weeks) - 1  # end of week 90
    assert np.allclose(snap['target_S'], S), 'snapshot S != forecast+SS at origin 90'
    on_hand = snap['on_hand_before_order']; on_order = snap['on_order_before_order']
    inv_position = snap['inv_position_before_order']
    suggested = snap['suggested_order']
    assert np.allclose(suggested, np.maximum(np.ceil(np.round(S - inv_position, 8)), 0))
    weekly_fc = np.maximum(fc90 / 5.0, 1e-9)
    cover_weeks = on_hand / weekly_fc
    risk = np.where((abc == 'A') & (cover_weeks < 4), '高',
           np.where(((abc != 'C') & (cover_weeks < 5)) | ((suggested > 0) & (cover_weeks < 2)), '中', '低'))
    repl = pd.DataFrame({'sku': skus[idx], 'abc': abc, 'xyz': xyz, 'pattern': pattern,
                         'ref_price': prices, 'forecast_5w': fc90, 'safety_stock': ssD,
                         'target_S': S, 'alpha': d_alpha,
                         'on_hand_before_order': on_hand, 'on_order_before_order': on_order,
                         'inv_position_before_order': inv_position,
                         'on_hand': on_hand, 'on_order': on_order, 'inv_position': inv_position,
                         'net_suggested_order': suggested,
                         'suggested_order_amount': suggested * prices,
                         'cover_weeks_on_hand': cover_weeks, 'risk_level': risk,
                         'decision_week': 90, 'strategy': 'D_tiered_tieredABCXYZ'})
    assert (repl['net_suggested_order'] > 0).sum() > 0, 'replenishment table all zero'
    repl_summary = {'decision_week': 90, 'strategy': 'D_tiered_tieredABCXYZ',
                    'skus': int(len(repl)),
                    'skus_with_suggested_order': int((suggested > 0).sum()),
                    'total_suggested_units': float(suggested.sum()),
                    'total_suggested_amount': float((suggested * prices).sum()),
                    'risk_counts': {k: int((risk == k).sum()) for k in ('高', '中', '低')}}
    repl.to_csv(os.path.join(OUT, 'replenishment.csv'), index=False)
    with pd.ExcelWriter(os.path.join(OUT, 'replenishment.xlsx'), engine='openpyxl') as xl:
        repl.to_excel(xl, sheet_name='replenishment', index=False)
        pd.DataFrame(strategies).T.to_excel(xl, sheet_name='strategies_raw')
    # anomaly list (recent net demand as known at origin 90)
    recent = D.asof_history(P, adj, 90)[idx][:, 78:91]
    hist_mean = train_hist.mean(axis=1)
    anom = []
    for i in range(n):
        if abc[i] == 'A' and recent[i].sum() == 0:
            anom.append((skus[idx][i], abc[i]+xyz[i], 'A类近期零销量(疑似停售)', '高', '核查停售/缺货'))
        elif hist_mean[i] > 0 and recent[i].mean() > 3*hist_mean[i]:
            anom.append((skus[idx][i], abc[i]+xyz[i], '销量突增>3倍', '中', '核实一次性大单'))
        elif pattern[i] == 'Lumpy' and abc[i] == 'A':
            anom.append((skus[idx][i], abc[i]+xyz[i], 'A类块状需求', '中', '分位数安全库存复核'))
    pd.DataFrame([(a[0],a[1],a[2],a[3],a[4],'pre_origin90') for a in anom], columns=['sku','class','anomaly','risk','action','window_tag']).to_csv(
        os.path.join(OUT, 'anomalies.csv'), index=False)
    # ---- SQL store. training_demand_long = weeks 0..77 net demand AS KNOWN
    # at train end (the exact series ABC was computed from), so the Pareto
    # query SUM(qty)*ref_price over the training period reproduces ABC.
    # weekly_flow = gross demand + cancellation returns by occurrence week.
    db = sqlite3.connect(os.path.join(OUT, 'retail.db'))
    sku_dim = pd.DataFrame({'sku': skus[idx], 'abc': abc, 'xyz': xyz, 'pattern': pattern,
                            'ref_price': prices, 'train_sales_amount': cls['sales_train'][idx]})
    sku_dim.to_sql('sku_dim', db, if_exists='replace', index=False)
    train_long = pd.DataFrame({
        'sku': np.repeat(skus[idx], TRAIN_END),
        'week_idx': np.tile(np.arange(TRAIN_END), n),
        'qty': train_hist.ravel()})
    train_long.to_sql('training_demand_long', db, if_exists='replace', index=False)
    replay_returns = R.copy()
    replay_returns[:, val_weeks] = _valD['restocked']
    replay_returns[:, test_weeks] = _testD['restocked']
    flow_long = pd.DataFrame({
        'sku': np.repeat(skus[idx], N_WEEKS),
        'week_idx': np.tile(np.arange(N_WEEKS), n),
        'gross_demand': G.ravel(), 'paired_qty': R.ravel(), 'returns_qty': replay_returns.ravel(),
        'net_flow': (G - replay_returns).ravel()})
    flow_long.to_sql('weekly_flow', db, if_exists='replace', index=False)
    weekly = pd.DataFrame(G, columns=[f'w{i}' for i in range(N_WEEKS)])  # gross demand, wide (compat)
    weekly.insert(0, 'sku', skus[idx]); weekly.insert(1, 'abc', abc); weekly.insert(2, 'xyz', xyz)
    weekly.insert(3, 'ref_price', prices)
    weekly.to_sql('weekly_demand', db, if_exists='replace', index=False)
    repl.to_sql('replenishment', db, if_exists='replace', index=False)
    db.commit()
    # validate every query in sql/queries.sql actually runs on this DB
    sql_text = open(os.path.join(ROOT, 'sql', 'queries.sql')).read()
    statements = [q.strip() for q in sql_text.split(';') if 'SELECT' in q.upper()]
    sql_validation = {'query_row_counts': []}
    pareto = None
    for qi, q in enumerate(statements):
        rows = db.execute(q).fetchall()
        sql_validation['query_row_counts'].append(len(rows))
        if qi == 1:
            pareto = rows
    abc_map = dict(zip(skus[idx], abc))
    match = sum(1 for sku, _amt, _cum, abc_rep in pareto if abc_map.get(sku) == abc_rep)
    sql_validation['pareto_abc_match_rate'] = float(match / max(len(pareto), 1))
    sql_validation['pareto_rows'] = len(pareto)
    sql_validation['net_replenishment_alert_rows'] = sql_validation['query_row_counts'][3]
    assert sql_validation['pareto_abc_match_rate'] == 1.0, sql_validation
    assert sql_validation['net_replenishment_alert_rows'] > 0, sql_validation
    db.close()
    np.savez_compressed(os.path.join(OUT, 'series.npz'), gross=G, returns=R, prices=prices,
                        abc=abc, xyz=xyz, pattern=pattern, skus=skus[idx])

    metrics = {'ml_backend': 'LGBMRegressor' if __import__('importlib.util',fromlist=['util']).find_spec('lightgbm') else 'HistGradientBoostingRegressor', 'audit': audit, 'n_main_skus': int(n), 'chosen_method_by_pattern': chosen,
               'selection_cv_wape': sel_wape, 'forecast_eval': eval_res,
               'strategies': strategies, 'class_fills': class_fills, 'bootstrap': boot,
               'sensitivity': sens, 'tradeoff_alpha': tradeoff, 'nine_grid': nine,
               'pattern_counts': pat_summary, 'ref_budget_val_amount': float(ref_budget),
               'selection_origin_counts': sel_origin_counts,
               'calibration_origin_counts': cal_origin_counts,
               'cancellation_replay': {
                   'validation_gross_demand': float(G[:, val_weeks].sum()),
                   'validation_paired': float(R[:, val_weeks].sum()),
                   'validation_returns': _valD['total_returns'],
                   'test_gross_demand': float(G[:, test_weeks].sum()),
                   'test_paired': float(R[:, test_weeks].sum()),
                   'test_returns': _testD['total_returns'],
                   'note': 'D strategy: paired quantity times realized SKU-week fill fraction, restocked after cancel-week demand. Historical pre-validation sales deemed fulfilled.'},
               'replenishment_summary': repl_summary,
               'sql_validation': sql_validation,
               'calibration_residual_pool_sizes': {k: {str(H): {p: int(len(v)) for p, v in d.items()}
                                                  for H, d in hd.items()} for k, hd in resid_pool.items()}}
    json.dump(metrics, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({'test_eval': eval_res['test'], 'D': strategies['D_tiered_tieredABCXYZ']['test'],
                      'A': strategies['A_unified_uniform']['test'], 'boot': boot}, indent=1, default=str))
    return metrics

if __name__ == '__main__':
    main()
