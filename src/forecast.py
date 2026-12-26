"""Shared candidate pool for unified vs tiered forecasting (V4 fairness)."""
import numpy as np
from .config import H_MAX, SEED

METHODS = ['naive','seasonal_naive','ma4','ses','holt','croston','sba','lgbm_global']

def _ses(hist, alpha=0.2):
    level = hist[:, 0].copy()
    for t in range(1, hist.shape[1]):
        level = alpha * hist[:, t] + (1 - alpha) * level
    return level

def _holt(hist, alpha=0.3, beta=0.1):
    level = hist[:, 0].copy(); trend = np.zeros(hist.shape[0])
    if hist.shape[1] > 1:
        trend = hist[:, 1] - hist[:, 0]
    for t in range(1, hist.shape[1]):
        prev = level.copy()
        level = alpha * hist[:, t] + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    return level, trend

def _croston(hist, alpha=0.1, sba=False):
    n, T = hist.shape
    z = np.zeros(n); p = np.ones(n); q = np.ones(n); seen = np.zeros(n, dtype=bool)
    for t in range(T):
        d = hist[:, t]; hit = d > 0
        first = hit & ~seen
        z[first] = d[first]; p[first] = q[first]; seen |= hit
        upd = hit & ~first
        z[upd] += alpha * (d[upd] - z[upd]); p[upd] += alpha * (q[upd] - p[upd])
        q = np.where(hit, 1.0, q + 1.0)
    fc = np.where(seen, z / np.maximum(p, 1e-9), 0.0)
    if sba:
        fc = fc * (1 - alpha / 2)
    return fc

def stat_forecast(hist, method, h=H_MAX):
    """hist: (n, T) as-of history. Returns (n, h) forecasts for next h weeks."""
    n, T = hist.shape
    out = np.zeros((n, h))
    if method == 'naive':
        out[:] = hist[:, -1:]
    elif method == 'seasonal_naive':
        if T < 52:
            raise ValueError(f"seasonal_naive requires T >= 52, got T={T}")
        for k in range(h):
            out[:, k] = hist[:, T - 52 + k]
    elif method == 'ma4':
        out[:] = hist[:, -4:].mean(axis=1, keepdims=True)
    elif method == 'ses':
        out[:] = _ses(hist)[:, None]
    elif method == 'holt':
        level, trend = _holt(hist)
        for k in range(h):
            out[:, k] = level + (k + 1) * trend
    elif method == 'croston':
        out[:] = _croston(hist)[:, None]
    elif method == 'sba':
        out[:] = _croston(hist, sba=True)[:, None]
    else:
        raise ValueError(method)
    return np.maximum(out, 0)

def _features(series_rows, t_idx):
    """series_rows (n,T); build features to predict week t_idx (0-based col)
    from cols < t_idx. t_idx may exceed T-1 for recursive steps (series padded)."""
    def lag(k):
        j = t_idx - k
        return series_rows[:, j] if j >= 0 else np.zeros(series_rows.shape[0])
    def rmean(k):
        j = max(0, t_idx - k)
        return series_rows[:, j:t_idx].mean(axis=1) if t_idx > j else np.zeros(series_rows.shape[0])
    def rstd(k):
        j = max(0, t_idx - k)
        return series_rows[:, j:t_idx].std(axis=1) if t_idx > j else np.zeros(series_rows.shape[0])
    woy = (t_idx % 52)
    nz13 = (series_rows[:, max(0,t_idx-13):t_idx] > 0).mean(axis=1) if t_idx > 0 else np.zeros(series_rows.shape[0])
    feats = [lag(1), lag(2), lag(3), lag(4), lag(8), lag(13), lag(26), lag(52),
             rmean(4), rmean(8), rmean(13), rmean(52), rstd(13), nz13,
             np.full(series_rows.shape[0], np.sin(2*np.pi*woy/52)),
             np.full(series_rows.shape[0], np.cos(2*np.pi*woy/52))]
    return np.column_stack(feats)

def lgbm_forecast(hist, h=H_MAX, train_weeks=52):
    """Global LightGBM strong baseline, trained only on hist, recursive."""
    try:
        from lightgbm import LGBMRegressor as _Reg
        kw = dict(objective='tweedie', tweedie_variance_power=1.4, n_estimators=300, learning_rate=0.05, num_leaves=63,
                  min_child_samples=40, random_state=SEED, verbose=-1, n_jobs=2)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor as _Reg
        kw = dict(loss='poisson', max_iter=300, learning_rate=0.05, min_samples_leaf=40, random_state=SEED)
    n, T = hist.shape
    start = min(52, max(8, T - 26)) if T < 60 else max(52, T - train_weeks)
    Xs, ys = [], []
    for t in range(start, T):
        Xs.append(_features(hist, t)); ys.append(hist[:, t])
    X = np.vstack(Xs); y = np.concatenate(ys)
    model = _Reg(**kw)
    model.fit(X, y)
    ext = np.hstack([hist, np.zeros((n, h))])
    for k in range(h):
        t = T + k
        pred = model.predict(_features(ext, t))
        ext[:, t] = np.maximum(pred, 0)
    return ext[:, T:]

def forecast_all(hist, methods=METHODS):
    out = {}
    for m in methods:
        out[m] = lgbm_forecast(hist) if m == 'lgbm_global' else stat_forecast(hist, m)
    return out

def wape(pred, actual):
    den = np.abs(actual).sum()
    return float(np.abs(pred - actual).sum() / den) if den > 0 else float('nan')

def bias(pred, actual):
    den = actual.sum()
    return float((pred - actual).sum() / den) if den > 0 else float('nan')
