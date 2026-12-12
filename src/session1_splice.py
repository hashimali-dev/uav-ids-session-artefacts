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


# ===== Mixed-window injection test (semi-synthetic) =====
# Appended to setup_part.py. Usage: python injection_test.py Dataset_T-ITS.csv exp.py preprocessing.py OUTDIR
import time
from sklearn.ensemble import HistGradientBoostingClassifier
OUT = sys.argv[4]; THR = 0.5; RUN = 5   # threshold and alarm rule fixed in advance
def gb(): return HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.1, class_weight='balanced', random_state=42)
A['capk'] = A.groupby('class')['cap'].transform(lambda s: pd.factorize(s)[0]); Ac['capk'] = A['capk'].values
A['t'] = pd.to_numeric(A['timestamp_c']).values
FEATS = {'per-packet': keepA, 'per-packet + window': keepA + TEMP}

def windows(df):
    """Authors' window features on one stream (no class grouping: the stream may mix classes)."""
    D = df.copy(); D['class_real'] = D['class']; D['class'] = 'stream'; D = D.reset_index(drop=True)
    D = G['window_feats'](D); D['class'] = D['class_real'].values; return D.drop(columns='class_real')

# v2 (after review): each synthetic stream is built once from a seed derived from its design tuple and scored by
# both detectors (paired comparison); benign frames are split by whether their W-frame window holds attack frames;
# attack-frame recall is split into de-authentication and other frames; streams with no alarm are counted.
W = 20
def deauth_mask(df):
    if 'wlan.fc.type' not in df or 'wlan.fc.subtype' not in df: return np.zeros(len(df), bool)
    ty = pd.to_numeric(df['wlan.fc.type'], errors='coerce'); st = pd.to_numeric(df['wlan.fc.subtype'], errors='coerce')
    return ((ty == 0) & (st == 12)).values

def splice(ben, att, L, kind, rng):
    mid = len(ben) // 2; start = rng.integers(0, max(1, len(att) - L)); burst = att.iloc[start:start + L].copy()
    med = float(np.median(ben['time_since_last_packet']))
    burst.iloc[0, burst.columns.get_loc('time_since_last_packet')] = med
    post = ben.iloc[mid:].copy(); post.iloc[0, post.columns.get_loc('time_since_last_packet')] = med
    S = pd.concat([ben.iloc[:mid], burst, post], ignore_index=True)
    S['is_burst'] = np.r_[np.zeros(mid), np.ones(len(burst)), np.zeros(len(post))].astype(bool)
    S['pos'] = np.r_[np.full(mid, -1), np.arange(len(burst)), np.full(len(post), -1)]
    S['kind'] = kind; return S

def superpose(ben, att, keep_frac, kind, rng):
    n = len(ben); t0, t1 = ben['t'].iloc[n // 3], ben['t'].iloc[2 * n // 3]; dur = t1 - t0
    a = att.copy(); a['t'] = a['t'] - a['t'].iloc[0]; a = a[a['t'] <= dur]
    if keep_frac < 1: a = a[rng.random(len(a)) < keep_frac]
    a['t'] = a['t'] + t0
    S = pd.concat([ben.assign(is_burst=False), a.assign(is_burst=True)]).sort_values('t', kind='stable').reset_index(drop=True)
    S['time_since_last_packet'] = np.r_[ben['time_since_last_packet'].iloc[0], np.diff(S['t'].values)]
    S['pos'] = -1; S.loc[S.is_burst, 'pos'] = np.arange(S.is_burst.sum()); S['kind'] = kind
    return S

def score(S, model, cols, base):
    Sw = windows(S) if any(c in TEMP for c in cols) else S
    p = model.predict_proba(Sw[cols].values.astype(np.float32))[:, 1] >= THR
    burst = S['is_burst'].values; pos = S['pos'].values
    # benign frames whose W-frame window (this frame and the W-1 before it) holds at least one attack frame
    touched = (np.convolve(burst.astype(int), np.ones(W, int), 'full')[:len(burst)] > 0) & ~burst
    clean = ~burst & ~touched
    run = np.convolve(p.astype(int), np.ones(RUN, int), 'full')[:len(p)] >= RUN
    out = dict(base, n=len(S), attack_frames=int(burst.sum()), attack_fraction=float(burst.mean()),
               fp_clean=float(p[clean].mean()), alarm_clean=float(run[clean].mean()),
               fp_touched=float(p[touched].mean()) if touched.any() else np.nan,
               alarm_touched=float(run[touched].mean()) if touched.any() else np.nan, n_touched=int(touched.sum()))
    if burst.any() and base['source'] != 'benign (control)':
        da = deauth_mask(S)
        out['recall_all'] = float(p[burst].mean())
        out['recall_deauth'] = float(p[burst & da].mean()) if (burst & da).any() else np.nan
        out['recall_other'] = float(p[burst & ~da].mean()) if (burst & ~da).any() else np.nan
        on = np.where(burst)[0][0]; hit = np.where(run[on:] & burst[on:])[0]
        out['latency_frames'] = int(hit[0]) if len(hit) else np.nan; out['alarmed'] = bool(len(hit))
    elif burst.any():
        out['control_inserted_fp'] = float(p[burst].mean())
    return out

# ===== Round 4: same-session splice inside session 1 (DoS vs replay), with a same-class control =====
# Session 1 = the three DoS flights and the first two replay flights (Section 3.2). Only two replay flights exist there,
# so the host is a DoS flight (a deviation from the preregistered host/donor roles, disclosed): replay frames from a
# held-out replay flight, or (control) DoS frames from another held-out DoS flight, are spliced into a held-out DoS flight.
# Training uses the one remaining DoS flight and the one remaining replay flight. Expected result, stated in advance:
# inserted replay frames are called "replay" no more often than inserted control frames (flight identity, not attack type).
yr = (A['class'] == 'Replay').astype(int).values          # 1 = replay, 0 = DoS
dos_caps = [c for c in pd.unique(A.loc[A['class'] == 'DoS attack', 'cap'])]
rep_caps = list(A[A['class'] == 'Replay'].groupby('cap')['t'].min().sort_values().index[:2])
print('session-1 DoS flights', dos_caps, 'replay flights', rep_caps, flush=True)
flight = {c: A[A['cap'] == c].reset_index(drop=True) for c in dos_caps + rep_caps}
rows = []
for h in dos_caps:
    for d2 in [c for c in dos_caps if c != h]:
        for r in rep_caps:
            tr_caps = [c for c in dos_caps if c not in (h, d2)] + [c for c in rep_caps if c != r]
            tr = np.where(np.isin(A['cap'].values, tr_caps))[0]
            for fname, cols in FEATS.items():
                m = gb().fit(Ac[cols].values[tr].astype(np.float32), yr[tr])
                for kind, donor in [('replay frames (attack change)', flight[r]), ('DoS frames from another flight (control)', flight[d2])]:
                    for L in [200, 1000]:
                        S = splice(flight[h], donor, L, kind, np.random.default_rng([h, d2, r, L]))
                        Sw = windows(S) if any(c in TEMP for c in cols) else S
                        p = m.predict_proba(Sw[cols].values.astype(np.float32))[:, 1] >= THR
                        b = S['is_burst'].values
                        touched = (np.convolve(b.astype(int), np.ones(W, int), 'full')[:len(b)] > 0) & ~b
                        rows.append(dict(host=h, other_dos=d2, replay=r, features=fname, inserted=kind, L=L,
                                         inserted_called_replay=float(p[b].mean()), host_called_replay=float(p[~b & ~touched].mean()),
                                         n_train=len(tr)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'session1_splice.csv'), index=False)
S = R.groupby(['features', 'L', 'inserted']).agg(n=('host', 'size'), inserted_called_replay=('inserted_called_replay', 'mean'),
                                                  min=('inserted_called_replay', 'min'), max=('inserted_called_replay', 'max'),
                                                  host_called_replay=('host_called_replay', 'mean')).reset_index()
S.to_csv(os.path.join(OUT, 'session1_splice_summary.csv'), index=False)
key = ['host', 'other_dos', 'replay', 'features', 'L']
P = R.pivot_table(index=key, columns='inserted', values='inserted_called_replay').reset_index()
P['diff'] = P['replay frames (attack change)'] - P['DoS frames from another flight (control)']
PD = P.groupby(['features', 'L']).agg(mean_diff=('diff', 'mean'), positive=('diff', lambda s: f'{(s > 0).sum()}/{len(s)}')).reset_index()
PD.to_csv(os.path.join(OUT, 'session1_splice_paired.csv'), index=False)
pd.set_option('display.width', 200); print(S.round(3).to_string()); print(PD.round(3).to_string())
