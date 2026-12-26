"""(R,S) periodic-review simulation. Event order locked (V4 timing):
order placed at end of week t -> arrives beginning of week t+1+L.
Protection period = weeks t+1..t+L+1 (H=L+RP). Weekly loop:
arrivals -> gross demand (lost sales) -> cancellation returns restocked
(in the week the cancellation occurred, as-of replay) -> review/order.
The order decision snapshot (pre-order on-hand / on-order / inventory
position / target S / suggested qty) is recorded every week so a
replenishment table can report the state BEFORE the order was placed,
not a post-order recomputation (which is identically zero)."""
import numpy as np
from .config import SEED

def lead_time_pmf(lt_mean, cv):
    """Discrete integer lead-time distribution, support 1..6, mean~lt_mean."""
    if cv == 0:
        return {int(lt_mean): 1.0}
    sd = lt_mean * cv
    xs = np.arange(1, 2 * int(lt_mean))
    # discretized normal, renormalized, mean-shifted to match lt_mean closely
    from math import erf, sqrt
    def cdf(x):
        return 0.5 * (1 + erf((x - lt_mean) / (sd * sqrt(2))))
    p = np.array([cdf(x + 0.5) - cdf(x - 0.5) for x in xs])
    p = np.maximum(p, 1e-12); p = p / p.sum()
    lo, hi = -5.0, 5.0
    for _ in range(80):
        lam = (lo + hi) / 2
        q = p * np.exp(lam * xs); q = q / q.sum()
        if (xs * q).sum() < lt_mean: lo = lam
        else: hi = lam
    return {int(x): float(v) for x, v in zip(xs, q) if v > 1e-9}

def simulate(actual, cum_forecast, safety_stock, prices, lt_mean=4, lt_cv=0.0,
             seed=SEED, init_oh=None, init_pipeline=None, metric_start=0,
             order_last_week=False, init_cum_forecast=None, returns=None,
             return_events=None, week_start=0, prior_fill_rates=None,
             init_safety_stock=None):
    """actual (n,T) demand weeks; cum_forecast (n,T) protection-period
    cumulative forecast made at end of week t-1 for order at end of t-1...
    Convention: at end of week t (after demand), S_t = cum_forecast[:,t] + SS,
    where cum_forecast[:,t] forecasts weeks t+1..t+H. cum_forecast[:, -1] unused.
    Returns metrics dict + end state for warmup carry-over."""
    rng = np.random.default_rng(seed)
    n, T = actual.shape
    pmf = lead_time_pmf(lt_mean, lt_cv)
    lt_vals = np.array(list(pmf.keys())); lt_p = np.array(list(pmf.values()))
    max_lt = int(lt_vals.max())
    oh = np.zeros(n) if init_oh is None else init_oh.copy()
    pipeline = {}  # arrival week -> qty array
    if init_pipeline:
        pipeline = {k: v.copy() for k, v in init_pipeline.items()}
    ss0 = safety_stock[:, 0] if np.ndim(safety_stock) == 2 else safety_stock
    if init_safety_stock is not None:
        ss0 = init_safety_stock
    if init_oh is None:
        base = init_cum_forecast if init_cum_forecast is not None else np.zeros(n)
        oh = np.maximum(base + ss0, 0)
    if returns is not None and return_events is not None:
        raise ValueError('Use paired cancellation events or aggregate returns, not both')
    # Goods sold before the first simulated week are historical fulfilled sales.
    # Keep a per-SKU fulfillment fraction for every simulated purchase week.
    previous = np.empty((n, 0)) if prior_fill_rates is None else prior_fill_rates
    rates = np.zeros((n, previous.shape[1] + T))
    rates[:, :previous.shape[1]] = previous
    first_week = week_start - previous.shape[1]
    refundable = np.zeros(n)
    restocked = np.zeros((n, T))
    if returns is None:
        returns = np.zeros_like(actual, dtype=float)
    assert returns.shape == actual.shape
    demand_tot = filled = 0.0; total_arrivals = 0.0; total_filled_all = 0.0; amt_demand = amt_filled = 0.0
    total_returns = 0.0; returns_metric = 0.0
    order_log = []  # per-week decision snapshots (pre-order state)
    stockout_units = 0.0; stockout_weeks = 0; demand_weeks = 0; csl_hits = 0; weeks = 0
    inv_units = []; inv_amt = []
    per_sku_demand = np.zeros(n); per_sku_filled = np.zeros(n)
    for t in range(T):
        if t in pipeline:
            arr = pipeline.pop(t); total_arrivals += arr.sum(); oh = oh + arr
        d = actual[:, t]
        fill = np.minimum(oh, d); total_filled_all += fill.sum()
        oh = oh - fill
        short = d - fill
        if t >= metric_start:
            weeks += 1
            demand_tot += d.sum(); filled += fill.sum()
            amt_demand += (d * prices).sum(); amt_filled += (fill * prices).sum()
            stockout_units += short.sum()
            stockout_weeks += int((short > 0).sum())
            has = d > 0
            demand_weeks += int(has.sum())
            csl_hits += int((has & (short == 0)).sum())
            inv_units.append(oh.sum()); inv_amt.append((oh * prices).sum())
            per_sku_demand += d; per_sku_filled += fill
        # cancellation returns: restocked in the cancel week, after that
        # week's demand (within-week timing unknown; conservative), so
        # they reduce the order placed at this review but cannot fill
        # demand earlier in the same week.
        # Allocate partial fulfillment pro rata within the original SKU-week.
        # A later unrelated sale must never fund a known, unfilled purchase.
        col = previous.shape[1] + t
        np.divide(fill, d, out=rates[:, col], where=d > 0)
        if return_events is not None:
            ret = restocked[:, t]
            event = return_events.get(week_start + t)
            if event is not None:
                rows, bought, qty = event
                offsets = bought - first_week
                if np.any(offsets > col):
                    raise ValueError('Return precedes purchase')
                fractions = np.ones(len(rows))
                active = offsets >= 0
                fractions[active] = rates[rows[active], offsets[active]]
                np.add.at(ret, rows, qty * fractions)
        else:
            # Compatibility mode for datasets without a purchase-week link.
            refundable += fill
            ret = np.minimum(returns[:, t], refundable)
            refundable -= ret
            restocked[:, t] = ret
        if ret.any():
            oh = oh + ret; total_returns += ret.sum()
            if t >= metric_start:
                returns_metric += ret.sum()
        # review & order at end of week t
        if t < T - 1 or order_last_week:
            oo = sum(pipeline.values()) if pipeline else np.zeros(n)
            ip = oh + oo
            ss_t = safety_stock[:, t] if np.ndim(safety_stock) == 2 else safety_stock
            S = np.maximum(cum_forecast[:, t] + ss_t, 0)
            q = np.maximum(np.ceil(np.round(S - ip, 8)), 0)
            order_log.append({'t': t, 'on_hand_before_order': oh.copy(),
                              'on_order_before_order': oo.copy(),
                              'inv_position_before_order': ip.copy(),
                              'target_S': S.copy(), 'suggested_order': q.copy()})
            if lt_cv == 0:
                arr = t + 1 + int(lt_mean)
                pipeline[arr] = pipeline.get(arr, np.zeros(n)) + q
            else:
                draws = rng.choice(lt_vals, size=n, p=lt_p)
                for lv in lt_vals:
                    m = draws == lv
                    if m.any():
                        arr = t + 1 + int(lv)
                        pipeline[arr] = pipeline.get(arr, np.zeros(n)) + np.where(m, q, 0)
    m = {
        'fill_rate_units': float(filled / demand_tot) if demand_tot else float('nan'),
        'fill_rate_amount': float(amt_filled / amt_demand) if amt_demand else float('nan'),
        'csl_demand_weeks': float(csl_hits / demand_weeks) if demand_weeks else float('nan'),
        'stockout_units': float(stockout_units),
        'stockout_sku_weeks': int(stockout_weeks),
        'avg_inventory_units': float(np.mean(inv_units)) if inv_units else 0.0,
        'avg_inventory_amount': float(np.mean(inv_amt)) if inv_amt else 0.0,
        'demand_units': float(demand_tot),
        'per_sku_demand': per_sku_demand, 'per_sku_filled': per_sku_filled,
        'end_oh': oh, 'end_pipeline': pipeline,
        'total_arrivals': float(total_arrivals), 'total_filled': float(total_filled_all),
        'total_returns': float(total_returns), 'returns_units': float(returns_metric),
        'fill_rates': rates, 'restocked': restocked,
        'order_log': order_log,
        'last_order': order_log[-1] if order_log else None,
        'lt_pmf': {str(k): v for k, v in pmf.items()},
    }
    return m
