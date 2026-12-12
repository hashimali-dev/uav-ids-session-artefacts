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


# ===== Session-controlled tests (round 2) =====
# Usage: python session_tests.py Dataset_T-ITS.csv exp.py preprocessing.py
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
def gb(seed=42): return HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.1, class_weight='balanced', random_state=seed)
def rf(seed=42): return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', n_jobs=-1, random_state=seed)
A['capk'] = A.groupby('class')['cap'].transform(lambda s: pd.factorize(s)[0]); Ac['capk'] = A['capk'].values
# Session 1 = DoS flights 0-2 + replay flights 0-1 (see capture_sessions.csv)
S1 = Ac[(Ac['class'] == 'DoS attack') | ((Ac['class'] == 'Replay') & (Ac['capk'] <= 1))].copy()
S1y = (S1['class'] == 'Replay').astype(int).values
fo = np.where(S1['class'] == 'DoS attack', np.where(S1['capk'] == 1, 1, 0), np.where(S1['capk'] == 0, 0, 1))
O = Ac[(Ac['class'] == 'Replay') & (Ac['capk'] >= 2)]
rows = []
for mname, mk in [('GBDT_s42', gb), ('RF', rf)] + [(f'GBDT_s{s}', (lambda s=s: gb(s))) for s in [1, 2, 3, 4, 5]]:
    for cfg, cols in [('clean', keepA), ('clean+temp', keepA + TEMP)]:
        s = []
        for f in [0, 1]:
            tr, te = fo != f, fo == f; m = mk(); m.fit(S1[cols].values[tr].astype(np.float32), S1y[tr])
            s.append(f1_score(S1y[te], m.predict(S1[cols].values[te].astype(np.float32)), average='macro'))
        m = mk(); m.fit(S1[cols].values.astype(np.float32), S1y); p = m.predict(O[cols].values.astype(np.float32))
        rows.append(dict(model=mname, config=cfg, within_S1_f1=np.mean(s), within_folds=';'.join(f'{v:.3f}' for v in s),
                         replay_recall_flight2=p[O['capk'].values == 2].mean(), replay_recall_flight3=p[O['capk'].values == 3].mean()))
yb = (A['class'] != 'benign').astype(int).values
for feat in ['iat_std', 'iat_max', 'pkt_rate']:
    s = []
    for tr, te in lco_folds(yA, A['cap'].values):
        m = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0); m.fit(Ac[[feat]].values[tr], yb[tr])
        s.append(f1_score(yb[te], m.predict(Ac[[feat]].values[te]), average='macro'))
    rows.append(dict(model='depth3_tree', config=feat, within_S1_f1=np.nan, within_folds='binary LCO: ' + ';'.join(f'{v:.3f}' for v in s)))
pd.DataFrame(rows).to_csv('session_controlled_tests.csv', index=False); print(pd.DataFrame(rows).round(3).to_string())
