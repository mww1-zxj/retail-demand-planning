"""Data audit + cleaning. V4: cancellations handled as-of decision time,
never rewriting history across weeks (see asof_history)."""
import hashlib, io, os, urllib.request, zipfile
import numpy as np, pandas as pd
from .config import ROOT, WEEK0, N_WEEKS, TRAIN_END, NON_PRODUCT

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
COLS = ['invoice','sku','desc','qty','date','price','cust','country']

def download(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    zpath = os.path.join(cache_dir, "online_retail_ii.zip")
    if not os.path.exists(zpath):
        urllib.request.urlretrieve(URL, zpath)
    sha = hashlib.sha256(open(zpath,'rb').read()).hexdigest()
    return zpath, sha

def load_sheets(zpath):
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith('.xlsx')][0]
        raw = z.read(name)
    xl = pd.ExcelFile(io.BytesIO(raw))
    sheets = {}
    for s in xl.sheet_names:
        df = xl.parse(s); df.columns = COLS
        df['sku'] = df['sku'].astype(str).str.strip().str.upper()
        df['invoice'] = df['invoice'].astype(str)
        df['date'] = pd.to_datetime(df['date'])
        sheets[s] = df
    return sheets

def cross_sheet_dedup(a, b):
    """Remove from b the multiplicity-matched exact copies of rows in a."""
    ha = pd.util.hash_pandas_object(a[COLS], index=False)
    hb = pd.util.hash_pandas_object(b[COLS], index=False)
    ca = ha.value_counts(); cb = hb.value_counts()
    common = ca.index.intersection(cb.index)
    allowance = {h: min(ca[h], cb[h]) for h in common}
    keep = np.ones(len(b), dtype=bool); removed = 0
    seen = {}
    for i, h in enumerate(hb.values):
        if h in allowance:
            seen[h] = seen.get(h, 0) + 1
            if seen[h] <= allowance[h]:
                keep[i] = False; removed += 1
    return b[keep].reset_index(drop=True), removed

def pair_cancellations(df, window_days=30):
    """Match negative/C rows to earlier positive rows on cust+sku+price+|qty|.
    Returns (paired_original_idx, paired_cancel_idx, pairs_df)."""
    pos = df[(df.qty > 0)].copy(); neg = df[(df.qty < 0)].copy()
    pos['key'] = list(zip(pos.cust.fillna(-1), pos.sku, pos.price, pos.qty))
    neg['key'] = list(zip(neg.cust.fillna(-1), neg.sku, neg.price, -neg.qty))
    from collections import defaultdict, deque
    buckets = defaultdict(deque)
    for idx, k, d in zip(pos.index, pos.key, pos.date):
        buckets[k].append((d, idx))
    paired_pos, paired_neg, rows = [], [], []
    neg_sorted = neg.sort_values('date')
    for idx, k, d, q in zip(neg_sorted.index, neg_sorted.key, neg_sorted.date, neg_sorted.qty):
        dq = buckets.get(k)
        chosen = None
        if dq:
            # earliest unmatched positive within window before cancel date
            tmp = deque()
            while dq:
                pd_, pidx = dq.popleft()
                if pd_ <= d and (d - pd_).days <= window_days:
                    chosen = (pd_, pidx); break
                tmp.append((pd_, pidx))
            # restore skipped (too old / future) entries preserving order
            buckets[k] = tmp + dq
        if chosen:
            paired_pos.append(chosen[1]); paired_neg.append(idx)
            rows.append((chosen[1], idx, chosen[0], d, -q))
    pairs = pd.DataFrame(rows, columns=['pos_idx','neg_idx','pos_date','neg_date','qty'])
    return paired_pos, paired_neg, pairs

def week_index(dates):
    w0 = pd.Timestamp(WEEK0)
    return ((pd.to_datetime(dates) - w0).dt.days // 7).values

def build(cache_dir):
    zpath, sha = download(cache_dir)
    cache_pkl = os.path.join(cache_dir, 'sheets_cache.pkl')
    if os.path.exists(cache_pkl):
        import pickle
        sheets = pickle.load(open(cache_pkl, 'rb'))
    else:
        sheets = load_sheets(zpath)
        import pickle
        pickle.dump(sheets, open(cache_pkl, 'wb'))
    names = list(sheets); a, b = sheets[names[0]], sheets[names[1]]
    audit = {'zip_sha256': sha, 'sheets': {}}
    for n, df in sheets.items():
        audit['sheets'][n] = {'rows': int(len(df)), 'date_min': str(df.date.min()),
                              'date_max': str(df.date.max()),
                              'within_exact_dup': int(df.duplicated(COLS).sum())}
    b2, removed = cross_sheet_dedup(a, b)
    audit['cross_sheet_dup_removed'] = int(removed)
    df = pd.concat([a, b2], ignore_index=True)
    audit['rows_after_dedup'] = int(len(df))
    audit['cancel_invoice_rows'] = int(df.invoice.str.startswith('C').sum())
    audit['negative_qty_rows'] = int((df.qty < 0).sum())
    audit['price_le0_rows'] = int((df.price <= 0).sum())
    audit['customer_missing_rows'] = int(df.cust.isna().sum())
    audit['sku_raw'] = int(df.sku.nunique())
    nonprod = df[df.sku.isin(NON_PRODUCT)]
    audit['non_product_rows'] = int(len(nonprod))
    audit['non_product_by_code'] = {k: int(v) for k, v in nonprod.sku.value_counts().items()}
    df = df[~df.sku.isin(NON_PRODUCT)].reset_index(drop=True)
    # pairing sensitivity
    sens = {}
    for w in (7, 30, 90):
        pp, pn, pairs = pair_cancellations(df, w)
        sens[str(w)] = {'paired': int(len(pp)), 'paired_qty': float(pairs.qty.sum()) if len(pairs) else 0.0}
    audit['pairing_sensitivity'] = sens
    paired_pos, paired_neg, pairs = pair_cancellations(df, 30)
    audit['paired_cancellations'] = int(len(paired_pos))
    audit['unpaired_negative_rows'] = int(((df.qty < 0).sum()) - len(paired_neg))
    audit['unpaired_negative_qty'] = float(-df.loc[(df.qty < 0) & (~df.index.isin(paired_neg)), 'qty'].sum())
    if len(pairs):
        audit['cross_week_pairs'] = int((week_index(pairs.pos_date) != week_index(pairs.neg_date)).sum())
    # positive demand transactions (paired originals flagged, not deleted here:
    # as-of construction decides visibility by decision time)
    pos = df[(df.qty > 0) & (df.price > 0)].copy()
    pos['week'] = week_index(pos.date)
    pos = pos[(pos.week >= 0) & (pos.week < N_WEEKS)]
    pos['paired'] = pos.index.isin(set(paired_pos))
    # cancel week for paired originals
    cancel_week = {}
    if len(pairs):
        cw = week_index(pairs.neg_date)
        for pidx, w in zip(pairs.pos_idx, cw):
            cancel_week[pidx] = int(w)
    pos['cancel_week'] = [cancel_week.get(i, -1) for i in pos.index]
    audit['positive_rows_used'] = int(len(pos))
    audit['max_single_qty_after_pairing'] = float(pos.loc[~pos.paired, 'qty'].max())
    audit['extreme_qty_gt_1000_unpaired'] = int(((pos.qty > 1000) & (~pos.paired)).sum())
    return audit, pos

def weekly_matrices(pos):
    skus = np.sort(pos.sku.unique())
    sidx = {s: i for i, s in enumerate(skus)}
    P = np.zeros((len(skus), N_WEEKS))          # all positive qty
    # adjustment[sku, orig_week, cancel_week] aggregated as list of (sku,ow,cw,qty)
    adj = pos[pos.paired].groupby(['sku','week','cancel_week'], as_index=False).qty.sum()
    g = pos.groupby(['sku','week'], as_index=False).qty.sum()
    P[[sidx[s] for s in g.sku], g.week.values] = g.qty.values
    adj_rows = [(sidx[s], int(w), int(cw), float(q)) for s, w, cw, q in
                zip(adj.sku, adj.week, adj.cancel_week, adj.qty)]
    return skus, P, adj_rows

def asof_history(P, adj_rows, origin):
    """Demand history weeks [0..origin] as known at end of `origin`:
    a paired original is removed only if its cancellation week <= origin.
    No cross-week rewriting of decisions made before the cancellation."""
    H = P[:, :origin+1].copy()
    for s, ow, cw, q in adj_rows:
        if cw <= origin and ow <= origin:
            H[s, ow] -= q
    return np.maximum(H, 0)

def final_series(P, adj_rows):
    """Ex-post net series: paired qty deducted from the ORIGINAL purchase
    week regardless of when the cancellation occurred. This uses future
    cancellation information, so it must NOT drive the inventory replay
    (see returns_matrix / gross replay in run_pipeline). Retained only as
    a diagnostic / ex-post net-demand reference."""
    F = P.copy()
    for s, ow, cw, q in adj_rows:
        if 0 <= ow < N_WEEKS:
            F[s, ow] -= q
    return np.maximum(F, 0)

def returns_matrix(shape, adj_rows):
    """Paired-cancellation qty placed in the week the cancellation
    OCCURRED (cancel week), for as-of inventory replay: gross demand
    leaves stock in the purchase week, the cancelled qty returns to
    stock in the cancel week. Cancellations after the last week are
    outside the replay horizon and dropped."""
    R = np.zeros(shape)
    for s, ow, cw, q in adj_rows:
        if 0 <= cw < shape[1]:
            R[s, cw] += q
    return R

def asof_net_slice(P, adj_rows, origin, horizon):
    """Realised net demand for target weeks origin+1..origin+horizon as
    known at the END of the horizon: cancellations occurring after the
    horizon do not rewrite the label (no post-horizon lookahead)."""
    hist = asof_history(P, adj_rows, origin + horizon)
    return hist[:, origin + 1:origin + 1 + horizon]

def classify_asof(P, adj_rows, prices_asof, origin):
    """SKU eligibility + ABC/XYZ + ADI/CV2 pattern using only information
    available at the end of `origin` (history weeks 0..origin as known
    then, reference prices from transactions up to `origin`). Early
    model-selection / calibration origins must use this, not the
    train-end (week 77) classification."""
    hist = asof_history(P, adj_rows, origin)
    return select_and_classify(hist, prices_asof, train_end=origin + 1)

def reference_prices_asof(pos, skus, origin):
    """Median transaction price using only weeks <= origin."""
    tr = pos[pos.week <= origin]
    med = tr.groupby('sku').price.median()
    return np.array([med.get(s, np.nan) for s in skus], dtype=float)

def reference_prices(pos, skus):
    return reference_prices_asof(pos, skus, TRAIN_END - 1)

def select_and_classify(final, prices, train_end=TRAIN_END):
    """Selection + ABC/XYZ + ADI/CV2 using training weeks only. Pure function
    of final[:, :train_end] and prices -> leakage-testable."""
    tr = final[:, :train_end]
    first = np.where(tr > 0, np.arange(train_end), 999).min(axis=1)
    active_weeks = (tr > 0).sum(axis=1)
    last = np.where(tr > 0, np.arange(train_end), -1).max(axis=1)
    gap = (train_end - 1) - last
    eligible = ((train_end - first) >= 52) & (active_weeks >= 8) & np.isfinite(prices) & (prices > 0)
    dormant = eligible & (gap > 26)
    watch = eligible & (gap > 13) & (gap <= 26)
    main = eligible & ~dormant
    sales = tr.sum(axis=1) * np.nan_to_num(prices)
    order = np.lexsort((np.arange(len(sales)), -sales))  # ties: sku order, matches SQL ORDER BY sales DESC, sku
    abc = np.full(len(final), 'C', dtype=object)
    # cumulative share computed over main SKUs only
    main_order = [i for i in order if main[i]]
    cs = np.cumsum(sales[main_order]) / max(sales[main].sum(), 1e-9)
    for rank, i in enumerate(main_order):
        abc[i] = 'A' if cs[rank] <= 0.80 else ('B' if cs[rank] <= 0.95 else 'C')
    mu = tr.mean(axis=1); sd = tr.std(axis=1)
    cv = np.where(mu > 0, sd / np.maximum(mu, 1e-9), 9.9)
    xyz = np.where(cv < 0.5, 'X', np.where(cv <= 1.0, 'Y', 'Z')).astype(object)
    adi = train_end / np.maximum(active_weeks, 1)
    nz_mean = np.where(active_weeks > 0, tr.sum(axis=1) / np.maximum(active_weeks, 1), 0)
    nz_var = np.zeros(len(final))
    for i in range(len(final)):
        v = tr[i][tr[i] > 0]
        nz_var[i] = v.var() if len(v) > 1 else 0.0
    cv2 = np.where(nz_mean > 0, nz_var / np.maximum(nz_mean, 1e-9)**2, 0)
    pattern = np.empty(len(final), dtype=object)
    for i in range(len(final)):
        if adi[i] < 1.32 and cv2[i] < 0.49: pattern[i] = 'Smooth'
        elif adi[i] < 1.32: pattern[i] = 'Erratic'
        elif cv2[i] < 0.49: pattern[i] = 'Intermittent'
        else: pattern[i] = 'Lumpy'
    return {'main': main, 'dormant': dormant, 'watch': watch, 'eligible': eligible,
            'abc': abc, 'xyz': xyz, 'pattern': pattern, 'adi': adi, 'cv2': cv2,
            'cv': cv, 'sales_train': sales, 'active_weeks': active_weeks, 'gap': gap}


def origin_universe(P, adj_rows, prices_asof, origin):
    """Compute model input rows and groups BEFORE any later-universe filter."""
    hist = asof_history(P, adj_rows, origin)
    cls = select_and_classify(hist, prices_asof, train_end=origin + 1)
    rows = np.flatnonzero(cls['main'])
    return rows, hist[rows], cls['pattern'][rows]


def cancellation_events(adj_rows, rows):
    """Map cancel week to (local SKU rows, purchase weeks, paired quantities)."""
    local = {i: j for j, i in enumerate(rows)}
    events = {}
    for i, purchase, cancel, qty in adj_rows:
        if i in local:
            if purchase > cancel or qty < 0:
                raise ValueError('Invalid paired cancellation')
            events.setdefault(cancel, []).append((local[i], purchase, qty))
    return {w: (np.array(i, int), np.array(p, int), np.array(q, float))
            for w, group in events.items() for i, p, q in [zip(*group)]}
