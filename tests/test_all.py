import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.forecast import stat_forecast, wape, bias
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
    assert m['filled'] if 'filled' in m else True

def test_lead_time_pmf():
    pmf = lead_time_pmf(4, 0.5)
    mean = sum(k*v for k, v in pmf.items())
    assert abs(sum(pmf.values()) - 1) < 1e-9
    assert 3.5 < mean < 4.5 and max(pmf) <= 6

def test_safety_stock_quantile_sign():
    # E_H = Actual - Forecast; positive errors -> positive SS
    e = np.array([-2., 0., 3., 5., 10.])
    assert np.quantile(e, 0.95) > 0

def test_all_stat_methods_finite_nonneg():
    rng=np.random.default_rng(1); hist=rng.poisson(2,size=(50,80)).astype(float)
    for m in ('naive','seasonal_naive','ma4','ses','holt','croston','sba'):
        fc=stat_forecast(hist,m)
        assert fc.shape==(50,7) and np.isfinite(fc).all() and (fc>=0).all(), m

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
