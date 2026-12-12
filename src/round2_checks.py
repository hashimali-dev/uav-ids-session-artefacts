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


# ===================== Round-2 checks =====================
import time, json
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
OUT = sys.argv[4]
t0 = time.time()
def log(*a):
    with open(f'{OUT}/round2_progress.log','a') as fh: print(f'[{time.time()-t0:6.0f}s]', *a, file=fh, flush=True)
out = []
def rec(check, task, cfg, prot, mn, s, **kw):
    s = np.asarray(s, float)
    out.append(dict(check=check, task=task, config=cfg, protocol=prot, model=mn, n=len(s), mean=s.mean(),
                    sd_ddof1=s.std(ddof=1) if len(s) > 1 else np.nan, per=';'.join(f'{v:.4f}' for v in s), **kw))
def save(): pd.DataFrame(out).to_csv(f'{OUT}/round2_checks.csv', index=False)
def blocked_k(y, k, purge=20):
    return G['blocked_folds'](y, None, k=k, purge=purge)
def mkmodel(mn, seed=42):
    if mn == 'RF': return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', n_jobs=-1, random_state=seed)
    return HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.1, class_weight='balanced', random_state=seed)
def sc(X, y, folds, mn='GBDT', seed=42):
    r = []
    for tr, te in folds:
        m = mkmodel(mn, seed); m.fit(X[tr], y[tr]); r.append(f1_score(y[te], m.predict(X[te]), average='macro'))
    return np.array(r)

yb = (A['class'] != 'benign').astype(int).values
CF = {'clean': keepA, 'clean+temp': keepA + TEMP, 'full+temp': NET_A + TEMP}

# (a) per-capture windows (Ac) vs original windows (A) under B-CV and FC, 3-class and binary
for task, y in [('3class', yA), ('binary', yb)]:
    for cfg in ['clean+temp', 'full+temp']:
        for prot, folds in [('B-CV', G['blocked_folds'](yA, None)), ('FC', forward_folds(yA))]:
            for win, D in [('segment', A), ('capture', Ac)]:
                for mn in ['GBDT']:
                    rec('a_window_scope', task, cfg, prot, mn, sc(D[CF[cfg]].values.astype(np.float32), y, folds, mn), window=win)
    log('a done', task); save()
# (d) binary under FC, cleaned without temporal
for mn in ['GBDT', 'RF']:
    rec('d_binary_FC', 'binary', 'clean', 'FC', mn, sc(A[keepA].values.astype(np.float32), yb, forward_folds(yA), mn))
save(); log('d done')

# (b) barometer-only probe under B-CV, FC, LCO (Tel-T1)
Xb = T[['barometer']].values.astype(np.float32)
for prot, folds in [('R-CV', list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xb, yT))), ('B-CV', G['blocked_folds'](yT, None)),
                    ('FC', forward_folds(yT)), ('LCO', lco_folds(yT, T['cap'].values))]:
    for mn in ['GBDT']:
        rec('b_barometer_only', '3class', 'telT1_barometer', prot, mn, sc(Xb, yT, folds, mn))
save(); log('b done')

# (c) Net-B (evil twin vs FDI) under LCO and the Wi-Fi-channel probe
B = G['clean'](segs[('net', 'B')], G['NET_B']).reset_index(drop=True)
B['cap'] = cap_ids(B); yB = enc(B)
capsB = B.groupby('class').cap.nunique().to_dict(); log('Net-B captures', capsB)
kB = int(min(capsB.values()))
NET_B, NET_B_ID = G['NET_B'], G['NET_B_ID']; keepB = [c for c in NET_B if c not in NET_B_ID]
for cfg, cols in [('netB_full', NET_B), ('netB_clean', keepB), ('netB_channel', ['wlan_radio.channel'])]:
    for mn in ['GBDT']:
        rec('c_netB_LCO', '2class', cfg, f'LCO(k={kB})', mn, sc(B[cols].values.astype(np.float32), yB, lco_folds(yB, B['cap'].values, k=kB), mn), captures=json.dumps(capsB))
save(); log('c done')

# (e) block-count sensitivity for B-CV
for k in [3, 5, 10]:
    for cfg, D, y, cols in [('netA_clean', A, yA, keepA), ('netA_clean+temp', A, yA, keepA + TEMP), ('telT1_full', T, yT, T1), ('telT1_clean', T, yT, keepT)]:
        rec('e_block_count', '3class', cfg, f'B-CV(k={k})', 'GBDT', sc(D[cols].values.astype(np.float32), y, blocked_k(y, k), 'GBDT'))
save(); log('e done')

# (g) residual-shortcut probe: can the capture be identified within each class from the cleaned features?
for cfg, D, cols in [('netA_clean', A, keepA), ('netA_clean+temp', Ac, keepA + TEMP), ('telT1_clean', T, keepT), ('telT1_full', T, T1)]:
    for cls in sorted(D['class'].unique()):
        sub = D[D['class'] == cls]; yc = pd.factorize(sub['cap'])[0]
        if len(np.unique(yc)) < 2: continue
        Xc = sub[cols].values.astype(np.float32)
        f = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xc, yc))
        r = []
        for tr, te in f:
            m = mkmodel('GBDT'); m.fit(Xc[tr], yc[tr]); r.append(accuracy_score(yc[te], m.predict(Xc[te])))
        maj = np.bincount(yc).max() / len(yc)
        rec('g_capture_id_probe', 'capture-ID within class', cfg, 'R-CV', 'GBDT', r, cls=cls, n_captures=int(len(np.unique(yc))), majority_baseline=maj)
save(); log('g done')

# (f) seed variability of the temporal gain (GBDT, 10 seeds; HistGB uses a random early-stopping split above 10k rows)
for task, y in [('3class', yA), ('binary', yb)]:
    for prot, folds, D in [('B-CV', G['blocked_folds'](yA, None), A), ('LCO', lco_folds(yA, A['cap'].values), Ac)]:
        for seed in range(10):
            a = sc(D[keepA].values.astype(np.float32), y, folds, 'GBDT', seed)
            b = sc(D[keepA + TEMP].values.astype(np.float32), y, folds, 'GBDT', seed)
            rec('f_seeds', task, 'clean', prot, 'GBDT', a, seed=seed)
            rec('f_seeds', task, 'clean+temp', prot, 'GBDT', b, seed=seed)
        save(); log('f done', task, prot)
log('ALL DONE')
