import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.forecast import lgbm_forecast, stat_forecast, wape, bias
from src.simulate import simulate, lead_time_pmf
from src.data import select_and_classify, pair_cancellations, cross_sheet_dedup, asof_history

def test_wape_bias_hand():
    assert abs(wape(np.array([10.,20.]), np.array([12.,18.])) - 4/30) < 1e-9
    assert abs(bias(np.array([10.,20.]), np.array([12.,18.])) - 0.0) < 1e-9

def test_ses_constant():
    hist = np.full((3, 20), 5.0)
    assert np.allclose(stat_forecast(hist, 'ses'), 5.0)

def test_croston_intermittent():
    hist = np.zeros((1, 20)); hist[0, ::4] = 8
    fc = stat_forecast(hist, 'croston')[0, 0]
    assert 1.0 < fc < 5.0

def test_pairing_ghost():
    df = pd.DataFrame({
        'invoice':['1','C2','3'], 'sku':['A','A','A'], 'desc':['x']*3,
        'qty':[1000,-1000,5], 'date':pd.to_datetime(['2011-01-01','2011-01-02','2011-01-03']),
        'price':[1.0]*3, 'cust':[1.0]*3, 'country':['UK']*3})
    pp, pn, pairs = pair_cancellations(df, 30)
    assert pp == [0] and pn == [1]

def test_cross_sheet_dedup_multiplicity():
    cols = ['invoice','sku','desc','qty','date','price','cust','country']
    row = ['1','A','x',5,pd.Timestamp('2010-12-05'),1.0,1.0,'UK']
    a = pd.DataFrame([row,row], columns=cols)
    b = pd.DataFrame([row,row,row], columns=cols)  # 2 copies overlap, 1 legit extra
    b2, removed = cross_sheet_dedup(a, b)
    assert removed == 2 and len(b2) == 1

def test_asof_no_cross_week_rewrite():
    P = np.zeros((1, 10)); P[0, 2] = 100
    adj = [(0, 2, 5, 100.0)]  # cancelled week5
    assert asof_history(P, adj, origin=4)[0, 2] == 100   # not yet known
    assert asof_history(P, adj, origin=5)[0, 2] == 0     # known now

def test_leakage_tamper_test_period():
    rng = np.random.default_rng(0)
    final = rng.poisson(3, size=(200, 104)).astype(float)
    prices = rng.uniform(1, 5, 200)
    c1 = select_and_classify(final, prices)
    tampered = final.copy(); tampered[:, 78:] = 9999
    c2 = select_and_classify(tampered, prices)
    for k in ('main','dormant','abc','xyz','pattern'):
        assert np.array_equal(c1[k], c2[k]), k

def test_sim_conservation_and_timing():
    # order end of week0, LT=1 -> arrives beginning week2; demand week1 from init stock
    actual = np.array([[0., 10., 10., 10.]])
    cum = np.full((1, 4), 10.0); ss = np.zeros(1); prices = np.array([2.0])
    m = simulate(actual, cum, ss, prices, lt_mean=1, init_oh=np.array([10.0]))
    assert m['demand_units'] == 30
    assert 0 <= m['fill_rate_units'] <= 1

def test_lead_time_pmf():
    pmf = lead_time_pmf(4, 0.5)
    mean = sum(k*v for k, v in pmf.items())
    assert abs(sum(pmf.values()) - 1) < 1e-9
    assert 3.5 < mean < 4.5 and max(pmf) <= 7

def test_safety_stock_quantile_sign():
    # E_H = Actual - Forecast; positive errors -> positive SS
    e = np.array([-2., 0., 3., 5., 10.])
    assert np.quantile(e, 0.95) > 0

def test_all_stat_methods_finite_nonneg():
    rng=np.random.default_rng(1); hist=rng.poisson(2,size=(50,80)).astype(float)
    for m in ('naive','seasonal_naive','ma4','ses','holt','croston','sba'):
        fc=stat_forecast(hist,m)
        assert fc.shape==(50,8) and np.isfinite(fc).all() and (fc>=0).all(), m

def test_wape_zero_actual_nan():
    assert np.isnan(wape(np.array([1.]),np.array([0.])))

def test_lead_pmf_variants():
    for cv in (0,0.3,0.5):
        pmf=lead_time_pmf(4,cv); assert abs(sum(pmf.values())-1)<1e-9

def test_sim_higher_ss_not_worse_fill():
    rng=np.random.default_rng(2); actual=rng.poisson(10,size=(100,13)).astype(float)
    cum=np.full((100,13),50.0); prices=np.ones(100)
    lo=simulate(actual,cum,np.zeros(100),prices,lt_mean=4)
    hi=simulate(actual,cum,np.full(100,50.0),prices,lt_mean=4)
    assert hi['fill_rate_units']>=lo['fill_rate_units']
    assert hi['avg_inventory_amount']>lo['avg_inventory_amount']

def test_classification_shares():
    rng=np.random.default_rng(3); final=rng.poisson(5,size=(300,104)).astype(float)
    c=select_and_classify(final,rng.uniform(1,3,300))
    assert c['main'].sum()>0
    assert set(np.unique(c['pattern']))<= {'Smooth','Erratic','Intermittent','Lumpy'}

def test_pairing_window_excludes_old():
    df=pd.DataFrame({'invoice':['1','C2'],'sku':['A','A'],'desc':['x']*2,'qty':[10,-10],
      'date':pd.to_datetime(['2011-01-01','2011-03-01']),'price':[1.,1.],'cust':[1.,1.],'country':['UK']*2})
    pp,_,_=pair_cancellations(df,30); assert pp==[]
    pp,_,_=pair_cancellations(df,90); assert pp==[0]

def test_seasonal_naive_rejects_short_history():
    import pytest
    with pytest.raises(ValueError):
        stat_forecast(np.ones((3,40)), 'seasonal_naive')
def test_lead_time_pmf_exact_mean_and_stress():
    for cv in (0,0.3,0.5):
        pmf=lead_time_pmf(4,cv); mean=sum(k*v for k,v in pmf.items())
        assert abs(mean-4.0)<1e-4
def test_sim_exact_conservation():
    actual=np.full((5,13),10.0); cum=np.full((5,13),50.0); init=np.full(5,50.0)
    m=simulate(actual,cum,np.zeros(5),np.ones(5),lt_mean=4,init_oh=init)
    assert abs(init.sum()+m['total_arrivals']-m['total_filled']-m['end_oh'].sum())<1e-6

def test_val_to_test_no_missing_order_hole():
    actual=np.full((5,13),10.0); cum=np.full((5,13),50.0)
    val=simulate(actual,cum,np.zeros(5),np.ones(5),lt_mean=4,order_last_week=True,init_oh=np.full(5,50.0))
    assert 17 in val['end_pipeline'] and val['end_pipeline'][17].sum()>0
    pipe={k-13:v for k,v in val['end_pipeline'].items() if k>=13}
    test=simulate(actual,cum,np.zeros(5),np.ones(5),lt_mean=4,init_oh=val['end_oh'],init_pipeline=pipe)
    assert test['fill_rate_units']>0

def test_init_oh_no_week0_lookahead():
    cum=np.full((5,1),50.0)
    for d in (0.0,5.0):
        m=simulate(np.full((5,1),d),cum,np.zeros(5),np.ones(5),lt_mean=4,init_cum_forecast=np.full(5,50.0))
        assert abs(m['end_oh'].sum()+(m['demand_units']-m['stockout_units'])-250.0)<1e-6

def test_ml_forecast_no_future_leakage_tamper():
    full=np.random.default_rng(0).poisson(5,size=(20,75)).astype(float)
    full2=full.copy(); full2[:,60:]=999999
    a=lgbm_forecast(full[:,:60]); b=lgbm_forecast(full2[:,:60])
    assert np.allclose(a,b)
def test_replenishment_net_order_formula():
    S=np.array([118.,100.]); oh=np.array([30.,120.]); oo=np.array([25.,0.])
    q=np.maximum(np.ceil(S-oh-oo),0); assert q.tolist()==[63.,0.]
def test_2d_dynamic_safety_stock():
    actual=np.full((5,13),10.0); cum=np.full((5,13),50.0); ss=np.tile(np.linspace(0,40,13),(5,1))
    m=simulate(actual,cum,ss,np.ones(5),lt_mean=4,init_oh=np.full(5,50.0))
    assert 0<=m['fill_rate_units']<=1
def test_lt_cv_stress_not_better():
    rng=np.random.default_rng(4); actual=rng.poisson(10,size=(200,13)).astype(float)
    cum=np.full((200,13),50.0)
    base=simulate(actual,cum,np.zeros(200),np.ones(200),lt_mean=4,lt_cv=0.0,init_oh=np.full(200,50.0))
    stress=simulate(actual,cum,np.zeros(200),np.ones(200),lt_mean=4,lt_cv=0.5,init_oh=np.full(200,50.0))
    assert stress['fill_rate_units']<=base['fill_rate_units']+0.02

# --- P1 audit fixes (2026-12-26): replenishment snapshot, cancellation
# replay timing, per-origin classification, SQL Pareto reproduction ---
from src.data import returns_matrix, asof_net_slice, classify_asof

def test_returns_restock_in_cancel_week_not_purchase_week():
    # buy 10 in week0 (filled from init stock), cancelled in week2,
    # demand again week3: only as-of replay makes week3 fillable, and the
    # return must not fill demand in week1 (before it occurred).
    actual = np.array([[10., 10., 0., 10.]])
    cum = np.zeros((1, 4)); ss = np.zeros(1); prices = np.ones(1)
    R = returns_matrix((1, 4), [(0, 0, 2, 10.0)])
    assert R[0].tolist() == [0., 0., 10., 0.]
    m = simulate(actual, cum, ss, prices, lt_mean=4,
                 init_oh=np.array([10.]), returns=R)
    # week0 filled 10, week1 stockout 10, week2 return +10, week3 filled 10
    assert m['stockout_units'] == 10 and m['total_filled'] == 20
    assert m['total_returns'] == 10

def test_conservation_with_returns():
    rng = np.random.default_rng(5)
    actual = rng.poisson(8, size=(20, 13)).astype(float)
    R = rng.poisson(1, size=(20, 13)).astype(float)
    init = np.full(20, 40.0)
    m = simulate(actual, np.full((20, 13), 40.0), np.zeros(20), np.ones(20),
                 lt_mean=4, init_oh=init, returns=R)
    lhs = init.sum() + m['total_arrivals'] + m['total_returns'] - m['total_filled']
    assert abs(lhs - m['end_oh'].sum()) < 1e-6

def test_last_order_snapshot_is_pre_order_not_post_order():
    # S=100, on hand 30, no pipeline: suggested 70. A post-order
    # recomputation would give max(ceil(100-(30+70)),0)=0 for every SKU.
    actual = np.zeros((1, 1)); cum = np.full((1, 1), 100.0)
    m = simulate(actual, cum, np.zeros(1), np.ones(1), lt_mean=4,
                 init_oh=np.array([30.]), order_last_week=True)
    snap = m['last_order']
    assert snap['inv_position_before_order'][0] == 30
    assert snap['suggested_order'][0] == 70
    assert snap['suggested_order'][0] == max(np.ceil(
        snap['target_S'][0] - snap['inv_position_before_order'][0]), 0)

def test_classify_asof_ignores_future_weeks():
    rng = np.random.default_rng(6)
    P = rng.poisson(3, size=(200, 104)).astype(float)
    adj = [(0, 10, 60, 5.0), (1, 55, 58, 3.0)]  # cancels after / before origin 56
    prices = rng.uniform(1, 5, 200)
    c1 = classify_asof(P, adj, prices, origin=56)
    P2 = P.copy(); P2[:, 57:] = 9999  # tamper everything after origin
    c2 = classify_asof(P2, adj, prices, origin=56)
    for k in ('main', 'eligible', 'dormant', 'abc', 'xyz', 'pattern'):
        assert np.array_equal(c1[k], c2[k]), k

def test_asof_net_slice_no_post_horizon_cancellation():
    P = np.zeros((1, 20)); P[0, 11] = 100; P[0, 12] = 50
    # origin 10, horizon 5 -> target weeks 11..15, label known at end of 15.
    # cancel of week11 purchase occurs week18 (after horizon): label keeps 100.
    # cancel of week12 purchase occurs week14 (inside): label drops to 0.
    adj = [(0, 11, 18, 100.0), (0, 12, 14, 50.0)]
    lab = asof_net_slice(P, adj, origin=10, horizon=5)
    assert lab[0, 0] == 100 and lab[0, 1] == 0

def test_sql_pareto_covers_training_and_price():
    sql = open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'sql', 'queries.sql')).read()
    assert 'training_demand_long' in sql and 'ref_price' in sql
    assert 'BETWEEN 0 AND 77' in sql
    assert 'w0+w1+w2' not in sql.replace(' ', '')
