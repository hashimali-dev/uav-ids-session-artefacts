"""leakage_audit.py: a configuration-driven leakage audit for tabular intrusion-detection datasets.

One script, no dataset-specific code: everything that differs between datasets lives in a JSON config.
Input: a tidy CSV (one row per packet/record, rows of each class in recording order) and a config.
Steps:
  1. Grouping: number of groups (captures) per class; flags classes recorded in a single group.
  2. Single-feature probe: depth-3 decision tree per feature, random stratified 5-fold, macro-F1.
  3. Random stratified 5-fold (R-CV) vs chronologically blocked, purged 5-fold (B-CV), and leave-group-out
     (LGO, 3 folds) when every class has >= 3 groups; Random Forest and histogram GBDT; dummy baselines.
Usage: python leakage_audit.py config.json OUTDIR
Config keys (see audit_netA.json / audit_uavnidd.json):
  name, csv, encoding, label, group (column name), steps (subset of ['probe', 'probe_ovr', 'cv']; groups and duplicates always run), drop_labels, min_class_rows, max_rows_per_class,
  exclude (never features: label, group, timestamps ...), feature_sets {name: {"drop": [...], "keep_only": [...]}},
  probe_flag_threshold, purge, seed
"""
import sys, json, os, time
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import sklearn

cfg = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SEED = cfg.get('seed', 42); PURGE = cfg.get('purge', 20); NAME = cfg['name']
log = open(os.path.join(OUT, f'{NAME}_audit.log'), 'w')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

# ---------- load ----------
D = pd.read_csv(cfg['csv'], encoding=cfg.get('encoding', 'utf-8'), low_memory=False)
lab, grp = cfg['label'], cfg['group']
D = D[D[lab].notna()]
D = D[~D[lab].isin(cfg.get('drop_labels', []))]
vc = D[lab].value_counts(); small = vc[vc < cfg.get('min_class_rows', 0)].index.tolist()
if small: say('classes dropped (fewer than min_class_rows):', {k: int(vc[k]) for k in small})
D = D[~D[lab].isin(small)].reset_index(drop=True)
if cfg.get('drop_duplicate_rows'):
    n0 = len(D); fc0 = [c for c in D.columns if c not in set(cfg.get('exclude', [])) | {lab, cfg['group']}]
    D = D[~D.duplicated(subset=fc0 + [lab])].reset_index(drop=True); say(f'exact duplicate rows removed before analysis: {n0 - len(D)} of {n0}')
cap = cfg.get('max_rows_per_class')
def thin(g):
    if not cap or len(g) <= cap: return g
    if cfg.get('thinning', 'systematic') == 'blocks':   # contiguous blocks keep neighbouring rows together
        nb = cfg.get('n_blocks', 20); L = cap // nb; starts = np.linspace(0, len(g) - L, nb).round().astype(int)
        return g.iloc[np.unique(np.concatenate([np.arange(s0, s0 + L) for s0 in starts]))]
    return g.iloc[np.linspace(0, len(g) - 1, cap).round().astype(int)]   # systematic: spread over the whole class
D = pd.concat([thin(g) for _, g in D.groupby(lab, sort=False)]).reset_index(drop=True)
say('thinning:', cfg.get('thinning', 'systematic') if cap else 'none')
# rows of each class must be contiguous and in recording order for blocked folds
D = pd.concat([g for _, g in D.groupby(lab, sort=False)]).reset_index(drop=True)
say(f'{NAME}: {len(D)} rows, classes:', D[lab].value_counts().to_dict())

def to_numeric(s):
    x = pd.to_numeric(s, errors='coerce')
    is_text = pd.api.types.is_string_dtype(s) or s.dtype == object
    if x.isna().mean() > 0.5 and is_text:                     # hex strings such as 0x0000
        h = s.astype(str).str.match(r'^0x[0-9a-fA-F]+$')
        if h.mean() > 0.5: x = s.where(h).map(lambda v: int(v, 16) if isinstance(v, str) else np.nan).astype(float)
    if x.isna().mean() > 0.5 and is_text:                     # remaining strings (addresses ...): sorted category codes
        x = pd.Series(pd.factorize(s.astype(str), sort=True)[0], index=s.index).astype(float)
    return x.fillna(-1.0)

excl = set(cfg.get('exclude', [])) | {lab, grp}
allf = [c for c in D.columns if c not in excl]
X_all = pd.DataFrame({c: to_numeric(D[c]) for c in allf})
X_all = X_all.loc[:, X_all.nunique() > 1]
y = pd.factorize(D[lab], sort=True)[0]; classes = sorted(D[lab].unique())
g = D[grp].astype(str).values

# ---------- 1. grouping ----------
gpc = D.groupby(lab)[grp].nunique().to_dict()
single = [c for c, n in gpc.items() if n == 1]
say('groups per class:', gpc); say('classes recorded in a single group:', single)
mixed = D.groupby(grp)[lab].nunique(); say('groups holding more than one class:', int((mixed > 1).sum()), 'of', len(mixed))

# ---------- 1b. duplicates ----------
fcols = list(X_all.columns)
dup = D[allf].duplicated()
say('exact duplicate rows (all feature columns, any class):', round(float(dup.mean()), 4))
say('duplicate share per class:', {c: round(float(D.loc[D[lab] == c, allf].duplicated().mean()), 3) for c in classes})
kk = pd.util.hash_pandas_object(D[allf].astype(str), index=False)
nlab = pd.Series(D[lab].values).groupby(kk.values).nunique()
say('distinct feature vectors carrying more than one label:', int((nlab > 1).sum()), 'of', len(nlab))
STEPS = cfg.get('steps', ['probe', 'cv'])

# ---------- folds ----------
def rcv(): return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
def bcv(k=5):
    fold = np.zeros(len(y), int)
    for c in np.unique(y):
        for f, bb in enumerate(np.array_split(np.where(y == c)[0], k)): fold[bb] = f
    res = []
    for f in range(k):
        te = np.where(fold == f)[0]; tr = fold != f
        for c in np.unique(y):
            ix = np.where((y == c) & (fold == f))[0]; cls = np.where(y == c)[0]
            if len(ix) == 0: continue
            lo, hi = ix.min(), ix.max(); tr[cls[((cls >= lo - PURGE) & (cls < lo)) | ((cls > hi) & (cls <= hi + PURGE))]] = False
        res.append((np.where(tr)[0], te))
    return res
def fcv(k=5):
    blk = np.zeros(len(y), int)
    for c in np.unique(y):
        for f, bb in enumerate(np.array_split(np.where(y == c)[0], k)): blk[bb] = f
    res = []
    for f in range(1, k):
        te = np.where(blk == f)[0]; tr = np.where(blk < f)[0]; keep = np.ones(len(tr), bool)
        for c in np.unique(y):
            ci = tr[y[tr] == c]
            if len(ci): keep[np.isin(tr, ci[-PURGE:])] = False
        res.append((tr[keep], te))
    return res
def lgo(k=3):
    fo = {}
    for c in np.unique(y):
        for j, gg in enumerate(pd.unique(g[y == c])): fo.setdefault(gg, j % k)
    f = np.array([fo[x] for x in g]); return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

def models():
    return {'RF': RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', n_jobs=-1, random_state=SEED),
            'GBDT': HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.1, class_weight='balanced', random_state=SEED),
            'Dummy-stratified': DummyClassifier(strategy='stratified', random_state=SEED)}
def run(X, folds):
    out = {}
    for mn, m0 in models().items():
        s = []
        for tr, te in folds:
            m = sklearn.base.clone(m0).fit(X[tr], y[tr]); s.append(f1_score(y[te], m.predict(X[te]), average='macro', labels=np.unique(y[te])))
        out[mn] = s
    return out

# ---------- 2. probe ----------
t0 = time.time(); P = []
for c in (X_all.columns if 'probe' in STEPS else []):
    x = X_all[[c]].values; s = []
    for tr, te in rcv():
        t = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0).fit(x[tr], y[tr]); s.append(f1_score(y[te], t.predict(x[te]), average='macro'))
    P.append(dict(feature=c, probe_macro_f1=np.mean(s), n_unique=int(X_all[c].nunique())))
P = pd.DataFrame(P, columns=['feature', 'probe_macro_f1', 'n_unique']).sort_values('probe_macro_f1', ascending=False)
thr = cfg.get('probe_flag_threshold', 0.95); P['at_or_above_threshold'] = P.probe_macro_f1 >= thr
P.to_csv(os.path.join(OUT, f'{NAME}_probe.csv'), index=False)
say(f'probe done ({time.time()-t0:.0f}s); top 8:'); say(P.head(8).round(4).to_string(index=False))

# ---------- 2b. one-vs-rest probe (added in round 4: with many classes a depth-3 tree has at most 8 leaves, so the
# multi-class probe cannot reach a high macro-F1; here each class is probed against all others, binary F1 of that class) ----
if 'probe_ovr' in STEPS:
    O = []
    for ci, cn in enumerate(classes):
        yb = (y == ci).astype(int)
        for c in X_all.columns:
            x = X_all[[c]].values; s = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, yb):
                t = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0).fit(x[tr], yb[tr]); s.append(f1_score(yb[te], t.predict(x[te])))
            O.append(dict(target_class=cn, feature=c, f1_class=np.mean(s)))
    O = pd.DataFrame(O); O.to_csv(os.path.join(OUT, f'{NAME}_probe_ovr.csv'), index=False)
    B = O.sort_values('f1_class', ascending=False).groupby('target_class').head(1).sort_values('f1_class', ascending=False)
    say('one-vs-rest probe, best single feature per class:'); say(B.round(4).to_string(index=False))

# ---------- 3. protocols ----------
R = []
can_lgo = min(gpc.values()) >= 3
say('leave-group-out possible (every class has >= 3 groups):', can_lgo)
ADDR = r'^(\d{1,3}\.){3}\d{1,3}$|^([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$'
def content_drops(cols, spec):
    # columns whose CONTENT looks like an address, or that are nearly unique per row (counters, clocks), whatever their name
    out = []
    for c in cols:
        raw = D[c].astype(str); addr = raw.str.match(ADDR).mean()
        if addr > spec.get('max_address_share', 0.01): out.append((c, f'address-like values {addr:.2f}'))
        elif X_all[c].nunique() / len(X_all) > spec.get('max_unique_ratio', 1.0): out.append((c, f'unique ratio {X_all[c].nunique() / len(X_all):.2f}'))
    return out
for fs, spec in (cfg['feature_sets'].items() if 'cv' in STEPS else []):
    cols = [c for c in X_all.columns if c not in set(spec.get('drop', []))]
    if 'keep_only' in spec: cols = [c for c in cols if c in spec['keep_only']]
    if spec.get('drop_by_content'):
        cd = content_drops(cols, spec['drop_by_content']); say(f'{fs}: dropped by content:', cd); cols = [c for c in cols if c not in {k for k, _ in cd}]
    dd = pd.DataFrame(X_all[cols].values).duplicated().mean()
    kk2 = pd.util.hash_pandas_object(X_all[cols], index=False); nl2 = pd.Series(y).groupby(kk2.values).nunique()
    say(f'{fs}: {len(cols)} features; duplicate rows {dd:.3f}; distinct vectors with more than one label {int((nl2 > 1).sum())} of {len(nl2)}')
    X = X_all[cols].values.astype(np.float32)
    protos = {'R-CV': rcv(), 'B-CV': bcv()}
    if cfg.get('forward_chaining'): protos['FC'] = fcv()
    if can_lgo: protos['LGO'] = lgo()
    for pn, folds in protos.items():
        for mn, s in run(X, folds).items():
            R.append(dict(dataset=NAME, feature_set=fs, n_features=len(cols), protocol=pn, model=mn, n_folds=len(s),
                          macro_f1_mean=np.mean(s), macro_f1_sd_ddof1=np.std(s, ddof=1), per_fold=';'.join(f'{v:.4f}' for v in s)))
        say(f'[{time.time()-t0:5.0f}s] {fs} {pn} done')
R = pd.DataFrame(R)
if len(R): R.to_csv(os.path.join(OUT, f'{NAME}_cv.csv'), index=False)
if len(R):
  piv = R.pivot_table(index=['feature_set', 'model'], columns='protocol', values='macro_f1_mean')
  if 'B-CV' in piv: piv['gap R-CV minus B-CV'] = piv['R-CV'] - piv['B-CV']
  say(piv.round(3).to_string())
json.dump(dict(dataset=NAME, rows=len(D), classes=classes, groups_per_class=gpc, single_group_classes=single,
               lgo_possible=bool(can_lgo), n_features_all=X_all.shape[1], sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, config=cfg),
          open(os.path.join(OUT, f'{NAME}_summary.json'), 'w'), indent=1, default=str)
