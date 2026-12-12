"""
Re-analysis added during review of
"Shortcut Learning in Cyber-Physical UAV Intrusion Detection".

Runs on the real public dataset (Dataset_T-ITS.csv, SHA-256 cae41d8cd6107f7e...,
https://github.com/uamughal/UAVs-Dataset-Under-Normal-and-Cyberattacks) and reuses the
authors' own exp.py (functions clean, window_feats, blocked_folds, models, feature lists).

Adds:
  1. sub-capture detection (gaps > 300 s or clock resets)
  2. forward-chaining CV (train on earlier blocks only, purge W)
  3. leave-capture-out CV (whole captures held out; window features recomputed per capture)
  4. dummy-classifier chance levels
  5. binary benign-vs-attack task with blocks built per ORIGINAL class (fixes exp2.py)
  6. per-fold scores, ddof=1 SDs and paired fold-level differences

Usage:  python reanalysis_extra.py  path/to/Dataset_T-ITS.csv  path/to/exp.py  path/to/preprocessing.py
Outputs: reanalysis_results.csv, paired_temporal_gain.csv, table7_gbdt_protocols.csv
"""
import sys, types, pickle, tempfile, os
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

DATA, EXP, PREP = sys.argv[1], sys.argv[2], sys.argv[3]
TH = 300  # seconds; a larger gap starts a new capture

# ---- 1. parse with the authors' schema parser, keeping segment order ----
code = open(PREP).read().replace('from imblearn.over_sampling import SMOTE', 'SMOTE=None').split('if __name__')[0]
prep = types.ModuleType('prep'); prep.__dict__['__file__'] = PREP; exec(code, prep.__dict__)
raw = pd.read_csv(DATA, header=None, dtype=str, low_memory=False)
schema = {("net", "A"): prep.NET_A_COLS, ("net", "B"): prep.NET_B_COLS, ("tel", "T1"): prep.TEL_T1_COLS, ("tel", "T2"): prep.TEL_T2_COLS}
segs_list, cur, buf = [], None, []
for vals in raw.itertuples(index=False):
    vals = list(vals); d = prep._detect_schema(vals)
    if d is not None:
        if buf: segs_list.append((cur, pd.DataFrame(buf, columns=schema[cur][:len(buf[0])])))
        cur, buf = d, []
    else:
        buf.append(vals[:len(schema[cur])])
if buf: segs_list.append((cur, pd.DataFrame(buf, columns=schema[cur][:len(buf[0])])))
segs = {}
for k, df in segs_list: segs.setdefault(k, []).append(df)
segs = {k: pd.concat(v, ignore_index=True) for k, v in segs.items()}
tmp = os.path.join(tempfile.mkdtemp(), 'segs.pkl'); pickle.dump(segs, open(tmp, 'wb'))

# ---- authors' experiment code ----
head = open(EXP).read().split("if __name__=='__main__':")[0].replace("segs=pickle.load(open('segs.pkl','rb'))", "segs=pickle.load(open(SEGP,'rb'))")
G = {'SEGP': tmp}; exec(head, G)
NET_A, NET_A_ID, T1, T1_ID, TEMP = G['NET_A'], G['NET_A_ID'], G['T1'], G['T1_ID'], G['TEMP']
A = G['window_feats'](G['clean'](segs[('net', 'A')], NET_A)); T = G['clean'](segs[('tel', 'T1')], T1)
def enc(df):
    c = sorted(df['class'].unique()); return df['class'].map({k: i for i, k in enumerate(c)}).values
yA, yT = enc(A), enc(T)
keepA = [c for c in NET_A if c not in NET_A_ID]; keepT = [c for c in T1 if c not in T1_ID]

def cap_ids(df, thr=TH):
    out = np.zeros(len(df), int); off = 0
    for _, g in df.groupby('class', sort=False):
        t = pd.to_numeric(g[[x for x in df.columns if x.startswith('timestamp')][0]]).values
        d = np.diff(t, prepend=t[0]); f = np.cumsum((d > thr) | (d < 0))
        out[g.index.values] = f + off; off += f.max() + 1
    return out
A['cap'] = cap_ids(A); T['cap'] = cap_ids(T)

def window_feats_cap(df, W=20):  # same features as exp.py, but windows never cross a capture gap
    D = df.copy(); D['class_bak'] = D['class']; D['class'] = D['cap'].astype(str)
    G['W'] = W; D = G['window_feats'](D); D['class'] = D['class_bak']; return D.drop(columns='class_bak')
Ac = window_feats_cap(A)

def forward_folds(y, k=5, purge=20):
    blk = np.zeros(len(y), int)
    for c in np.unique(y):
        for f, bb in enumerate(np.array_split(np.where(y == c)[0], k)): blk[bb] = f
    res = []
    for f in range(1, k):
        te = np.where(blk == f)[0]; tr = np.where(blk < f)[0]; keep = np.ones(len(tr), bool)
        for c in np.unique(y):
            ci = tr[y[tr] == c]
            if len(ci): keep[np.isin(tr, ci[-purge:])] = False
        res.append((tr[keep], te))
    return res

def lco_folds(y, cap, k=3):
    fold_of = {}
    for c in np.unique(y):
        for j, cp in enumerate(pd.unique(cap[y == c])): fold_of[cp] = j % k
    fo = np.array([fold_of[c] for c in cap])
    return [(np.where(fo != f)[0], np.where(fo == f)[0]) for f in range(k)]

def scores(X, y, folds, mn):
    s = []
    for tr, te in folds:
        m = DummyClassifier(strategy=mn, random_state=42) if mn in ('uniform', 'stratified', 'most_frequent') else G['models']()[mn]
        m.fit(X[tr], y[tr]); s.append(f1_score(y[te], m.predict(X[te]), average='macro'))
    return np.array(s)

"""Round 5 B: flight-invariance filter, flight-balanced weights and reference baselines under LCO (GBDT).
Appended to setup_part.py. Usage: python run_positive.py DATA exp.py preprocessing.py OUTDIR"""
import time
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
OUT = sys.argv[4]; PURGE = 20; MARGIN = 0.20

def flight_scores(X, y, cap, tr, cols):
    """per feature: max over classes (with >=2 training flights) of balanced accuracy minus 1/n_flights,
    identifying the flight from that feature alone; blocked halves within each flight, purge 20, both directions."""
    out = np.full(len(cols), -np.inf); trs = np.sort(tr)
    for c in np.unique(y[trs]):
        rc = trs[y[trs] == c]; flights = pd.unique(cap[rc])
        if len(flights) < 2: continue
        h1, h2 = [], []
        for f in flights:
            r = rc[cap[rc] == f]; m = len(r) // 2
            h1.append(r[:max(0, m - PURGE // 2)]); h2.append(r[m + PURGE // 2:])
        h1, h2 = np.concatenate(h1), np.concatenate(h2)
        for j in range(len(cols)):
            ba = []
            for a, b in ((h1, h2), (h2, h1)):
                t = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X[a, j:j + 1], cap[a])
                ba.append(balanced_accuracy_score(cap[b], t.predict(X[b, j:j + 1])))
            out[j] = max(out[j], np.mean(ba) - 1 / len(flights))
    return out

def gbdt(): return HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.1, class_weight='balanced', random_state=42)
def f1_fit(X, y, tr, te, w=None):
    m = gbdt().fit(X[tr], y[tr], sample_weight=w); return f1_score(y[te], m.predict(X[te]), average='macro')

configs = {'netA_clean+temp': (Ac, keepA + TEMP, yA), 'telT1_clean': (T, keepT, yT)}
rows, surv = [], []; t0 = time.time()
for cname, (D, cols, y) in configs.items():
    X = D[cols].values.astype(np.float32); cap = D['cap'].values; folds = lco_folds(y, cap)
    for fi, (tr, te) in enumerate(folds):
        def add(method, f, **kw): rows.append(dict(config=cname, fold=fi, method=method, macro_f1=f, **kw))
        for mn in ('most_frequent', 'stratified'):
            m = DummyClassifier(strategy=mn, random_state=42).fit(X[tr], y[tr]); add('dummy_' + mn, f1_score(y[te], m.predict(X[te]), average='macro'))
        add('GBDT_clean', f1_fit(X, y, tr, te))
        sc = flight_scores(X, y, cap, tr, cols)
        top = int(np.argmax(sc)); add('GBDT_single_most_flight_identifying', f1_fit(X[:, [top]], y, tr, te), feature=cols[top])
        drop = [j for j in range(len(cols)) if sc[j] > MARGIN]; keep = [j for j in range(len(cols)) if j not in drop]
        surv.append(dict(config=cname, fold=fi, n_features=len(cols), n_dropped=len(drop), dropped=';'.join(cols[j] for j in drop), kept=';'.join(cols[j] for j in keep)))
        add('B1_flight_invariance_filter', f1_fit(X[:, keep], y, tr, te) if keep else np.nan, n_kept=len(keep))
        rr = []
        for s in range(20):
            rk = np.sort(np.random.default_rng(s).choice(len(cols), len(keep), replace=False)); rr.append(f1_fit(X[:, rk], y, tr, te))
        add('B1_control_random_drop_mean20', float(np.mean(rr)), control_sd=float(np.std(rr, ddof=1)), n_kept=len(keep))
        w = np.ones(len(y))
        for c in np.unique(y[tr]):
            rc = tr[y[tr] == c]; fl, cnt = np.unique(cap[rc], return_counts=True); nf = len(fl)
            for f, n in zip(fl, cnt): w[rc[cap[rc] == f]] = len(rc) / (nf * n)
        add('B2_flight_balanced_weights', f1_fit(X, y, tr, te, w[tr]))
        print(f'[{time.time() - t0:5.0f}s] {cname} fold {fi}: ' + ', '.join(f"{r['method']}={r['macro_f1']:.3f}" for r in rows if r['config'] == cname and r['fold'] == fi), flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'positive_attempts_folds.csv'), index=False)
pd.DataFrame(surv).to_csv(os.path.join(OUT, 'filter_survivors.csv'), index=False)
base = R[R.method == 'GBDT_clean'].set_index(['config', 'fold']).macro_f1
S = []
for (cn, me), g in R.groupby(['config', 'method']):
    d = g.set_index('fold').macro_f1 - base.loc[cn]
    S.append(dict(config=cn, method=me, mean=g.macro_f1.mean(), sd=g.macro_f1.std(ddof=1), per_fold=';'.join(f'{v:.3f}' for v in g.macro_f1),
                  diff_vs_clean=d.mean(), folds_higher=int((d > 0).sum()), improvement=bool(d.mean() >= 0.02 and (d > 0).sum() >= 2)))
S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, 'positive_attempts_summary.csv'), index=False); print(S.round(3).to_string())
