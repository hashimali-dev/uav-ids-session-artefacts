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

"""Round 5: neural models (MLP, 1D-CNN, LSTM on within-capture sequences) under R-CV, B-CV, FC and LCO.
Appended to setup_part.py (same data, folds and window features as the tree analyses).
Usage: python run_neural.py DATA exp.py preprocessing.py OUTDIR [seeds] [max_epochs]"""
import time, json, torch, torch.nn as nn
OUT = sys.argv[4]; SEEDS = [int(s) for s in (sys.argv[5] if len(sys.argv) > 5 else '0,1,2').split(',')]
MAXEP = int(sys.argv[6]) if len(sys.argv) > 6 else 30
ONLY = sys.argv[7].split(',') if len(sys.argv) > 7 else None
torch.set_num_threads(2); SEQ = 16
FIXED = int(os.environ.get('FIXED_EPOCHS', '0'))  # sensitivity: no early stopping, all training rows

class MLP(nn.Module):
    def __init__(s, d, k):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, k))
    def forward(s, x): return s.f(x)
class CNN(nn.Module):
    def __init__(s, d, k):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        s.h = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, k))
    def forward(s, x): return s.h(s.c(x.unsqueeze(1)))
class LSTM(nn.Module):
    def __init__(s, d, k):
        super().__init__(); s.r = nn.LSTM(d, 64, batch_first=True, bidirectional=True); s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, k))
    def forward(s, x): o, _ = s.r(x); return s.h(o[:, -1])

def seq_index(cap):
    """for each row, indices of the previous SEQ-1 rows of the same capture and itself (-1 = padding)"""
    n = len(cap); idx = np.full((n, SEQ), -1, int)
    for k in range(SEQ):
        j = np.arange(n) - (SEQ - 1 - k); ok = (j >= 0); ok[ok] = cap[j[ok]] == cap[np.arange(n)[ok]]; idx[ok, k] = j[ok]
    return idx

def inner_val(y, cap, tr, protocol, purge):
    trs = np.sort(tr); val = []
    for c in np.unique(y[trs]):
        rc = trs[y[trs] == c]
        if protocol == 'R-CV':
            rng = np.random.default_rng(0); val.append(rng.choice(rc, max(1, int(0.1 * len(rc))), replace=False)); continue
        if protocol == 'LCO':
            caps = pd.unique(cap[rc])
            if len(caps) >= 2: val.append(rc[cap[rc] == caps[-1]]); continue
        runs = np.split(rc, np.where(np.diff(rc) > 1)[0] + 1); last = runs[-1]
        n = max(50, int(0.1 * len(last))); val.append(last[-n:])
    val = np.concatenate(val)
    drop = set(val.tolist())
    if protocol != 'R-CV':
        for c in np.unique(y[trs]):
            v = val[y[val] == c]; lo = v.min()
            drop |= set(trs[(y[trs] == c) & (trs < lo) & (trs >= lo - purge)].tolist())
    fit = np.array([i for i in trs if i not in drop])
    return fit, val

def fit_predict(kind, X, y, cap, tr, te, seed, protocol, purge):
    torch.manual_seed(seed); np.random.seed(seed); k = int(y.max()) + 1
    fit, val = inner_val(y, cap, tr, protocol, purge)
    small = min(np.bincount(y[val], minlength=k)[np.unique(y[tr])]) < 20
    if small or FIXED: fit, val = np.sort(tr), None
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6; Z = ((X - mu) / sd).astype(np.float32)
    if kind == 'LSTM':
        SI = seq_index(cap); Zp = np.vstack([Z, np.zeros((1, Z.shape[1]), np.float32)])
        def get(ix): return torch.from_numpy(Zp[SI[ix]])     # -1 picks the zero padding row
    else:
        def get(ix): return torch.from_numpy(Z[ix])
    m = {'MLP': MLP, 'CNN': CNN, 'LSTM': LSTM}[kind](Z.shape[1], k)
    w = torch.tensor(len(fit) / (k * np.bincount(y[fit], minlength=k).clip(1)), dtype=torch.float32)
    opt = torch.optim.Adam(m.parameters(), 1e-3); lossf = nn.CrossEntropyLoss(weight=w)
    best, bad, state = -1, 0, None; Y = torch.from_numpy(y.astype(np.int64))
    def predict(ix):
        m.eval(); out = []
        with torch.no_grad():
            for b in range(0, len(ix), 2048): out.append(m(get(ix[b:b + 2048])).argmax(1).numpy())
        return np.concatenate(out)
    for ep in range((FIXED or 15) if val is None else MAXEP):
        m.train(); perm = np.random.permutation(fit)
        for b in range(0, len(perm), 256):
            ix = perm[b:b + 256]; opt.zero_grad(); l = lossf(m(get(ix)), Y[ix]); l.backward(); opt.step()
        if val is None: state = {k_: v.clone() for k_, v in m.state_dict().items()}; continue
        f = f1_score(y[val], predict(val), average='macro')
        if f > best: best, bad, state = f, 0, {k_: v.clone() for k_, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 5: break
    m.load_state_dict(state)
    return f1_score(y[te], predict(te), average='macro'), ep + 1

configs = {'netA_clean': (A, Ac, keepA, yA), 'netA_clean+temp': (A, Ac, keepA + TEMP, yA), 'telT1_clean': (T, T, keepT, yT)}
rows = []; t0 = time.time()
for cname, (D, Dc, cols, y) in configs.items():
    capD = D['cap'].values; capC = Dc['cap'].values
    def prot_for(purge):
        return {'R-CV': (D, capD, list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))),
                'B-CV': (D, capD, G['blocked_folds'](y, None, purge=purge)),
                'FC': (D, capD, forward_folds(y, purge=purge)),
                'LCO': (Dc, capC, lco_folds(y, capC))}
    for kind in ['MLP', 'CNN', 'LSTM']:
        if ONLY and kind not in ONLY: continue
        purge = 20 if kind != 'LSTM' else (35 if 'temp' in cname else 16)
        for pn, (DD, cap, folds) in prot_for(purge).items():
            X = DD[cols].values.astype(np.float64)
            for seed in SEEDS:
                for fi, (tr, te) in enumerate(folds):
                    f, ep = fit_predict(kind, X, y, cap, tr, te, seed, pn, purge)
                    rows.append(dict(config=cname, model=kind, protocol=pn, seed=seed, fold=fi, purge=purge, macro_f1=f, epochs=ep))
                print(f'[{time.time() - t0:6.0f}s] {cname} {kind} {pn} seed {seed}: {np.mean([r["macro_f1"] for r in rows[-len(folds):]]):.3f}', flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'neural_protocols_folds.csv'), index=False)
R = pd.DataFrame(rows)
S = R.groupby(['config', 'model', 'protocol', 'seed']).macro_f1.mean().groupby(['config', 'model', 'protocol']).agg(['mean', 'std', 'min', 'max']).reset_index()
S.to_csv(os.path.join(OUT, 'neural_protocols_summary.csv'), index=False); print(S.round(3).to_string())
