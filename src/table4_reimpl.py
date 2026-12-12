"""
Re-implementation of the original benchmark (Table 4), written during review because the
authors' code for the neural models, XGBoost and the late-fusion stacker was not available.

Faithful to the authors' preprocessing.py: per sub-dataset, drop zero-variance columns,
LabelEncoder, StandardScaler and SMOTE fitted on the WHOLE sub-dataset, then a 70/10/20
stratified split (seed 42). Model settings follow Section 4.4 of the manuscript; settings the
manuscript does not give were fixed before running and never tuned (marked "review pick").

R-CV: random stratified 5-fold, scaler and SMOTE fitted inside each training fold, RF and XGBoost.

Usage: python table4_reimpl.py Dataset_T-ITS.csv preprocessing.py exp.py OUTDIR
"""
import sys, types, json, time, os, random
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

DATA, PREP, EXP, OUT = sys.argv[1:5]
SEED = 42
torch.set_num_threads(2)
def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

prep = types.ModuleType('prep'); prep.__dict__['__file__'] = PREP
exec(open(PREP).read().split("if __name__")[0], prep.__dict__)
segs = prep.load_and_split(DATA)
G = {}
src = open(EXP).read(); src = src[:src.find('def models')]
src = '\n'.join(l for l in src.split('\n') if 'pickle.load' not in l)
exec(src, G)                                   # authors' TEMP list and window_feats (W = 20)
TEMP = G['TEMP']

def subsets():
    a = prep.clean(segs[("net", "A")], prep.NET_A_FEATURES)
    yield 'Net-A (per-packet)', a, prep.NET_A_FEATURES
    aw = G['window_feats'](prep.clean(segs[("net", "A")], prep.NET_A_FEATURES))
    yield 'Net-A (+ temporal)', aw, prep.NET_A_FEATURES + TEMP
    yield 'Net-B', prep.clean(segs[("net", "B")], prep.NET_B_FEATURES), prep.NET_B_FEATURES
    yield 'Tel-T1', prep.clean(segs[("tel", "T1")], prep.TEL_T1_FEATURES), prep.TEL_T1_FEATURES
    t1 = prep.clean(segs[("tel", "T1")], list(prep.TEL_MERGE_MAP.keys()))
    t2 = prep.clean(segs[("tel", "T2")], [v[1] for v in prep.TEL_MERGE_MAP.values()])
    t1 = t1.rename(columns={k: v[0] for k, v in prep.TEL_MERGE_MAP.items()})[prep.TEL_MERGED_FEATURES + ['class']]
    t2 = t2.rename(columns={v[1]: v[0] for v in prep.TEL_MERGE_MAP.values()})[prep.TEL_MERGED_FEATURES + ['class']]
    yield 'Tel-merged', pd.concat([t1, t2], ignore_index=True), prep.TEL_MERGED_FEATURES

# ---------------- models ----------------
def rf(): return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', n_jobs=-1, random_state=SEED)
def xgb(n): return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, tree_method='hist',
                                 random_state=SEED, n_jobs=2, eval_metric='mlogloss' if n > 2 else 'logloss')
class MLP(nn.Module):
    def __init__(s, d, k):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
                                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, k))
    def forward(s, x): return s.f(x)
class CNN(nn.Module):   # features treated as a 1-channel sequence; kernel 3 (review pick)
    def __init__(s, d, k):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
                            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        s.h = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, k))
    def forward(s, x): return s.h(s.c(x.unsqueeze(1)))
class LSTM(nn.Module):  # bidirectional, hidden 64 (review pick), input = 8 consecutive rows
    def __init__(s, d, k):
        super().__init__(); s.l = nn.LSTM(d, 64, batch_first=True, bidirectional=True); s.h = nn.Linear(128, k)
    def forward(s, x): o, _ = s.l(x); return s.h(o[:, -1])
def seq8(X):
    """Sequence for row i = rows i-7..i of the SAME array, in array order (zero-padded at the start).
    After SMOTE and a shuffled split the array order has no temporal meaning (disclosed in the paper)."""
    P = np.vstack([np.zeros((7, X.shape[1]), X.dtype), X])
    return np.stack([P[i:i + 8] for i in range(len(X))])
def train_nn(kind, Xtr, ytr, Xv, yv, k):
    seed_all()
    if kind == 'LSTM': Xtr, Xv = seq8(Xtr), seq8(Xv)
    m = {'MLP': MLP, 'CNN': CNN, 'LSTM': LSTM}[kind](Xtr.shape[-1], k)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
    Xvt = torch.tensor(Xv, dtype=torch.float32)
    best, bstate, bad = -1, None, 0
    for ep in range(30):                       # max 30 epochs, early stopping patience 5 on val macro-F1 (review pick)
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):        # batch 256 (review pick)
            b = perm[i:i + 256]; opt.zero_grad(); l = lossf(m(Xt[b]), yt[b]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): f = f1_score(yv, m(Xvt).argmax(1).numpy(), average='macro')
        if f > best: best, bstate, bad = f, {kk: v.clone() for kk, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5: break
    m.load_state_dict(bstate); m.eval(); return m, ep + 1
def pred_nn(kind, m, X):
    if kind == 'LSTM': X = seq8(X)
    with torch.no_grad(): return m(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()

rows = []; t0 = time.time()
for name, df, feats in subsets():
    # ---- single split, exactly as the authors' preprocessing (SMOTE on everything, then 70/10/20) ----
    (Xtr, Xv, Xte, ytr, yv, yte), labels, fused = prep.process_one(name, df, feats)
    k = len(labels); res = dict(subset=name, n_features=len(fused))
    m1 = rf().fit(Xtr, ytr); res['RF'] = f1_score(yte, m1.predict(Xte), average='macro')
    m2 = xgb(k).fit(Xtr, ytr); res['XGBoost'] = f1_score(yte, m2.predict(Xte), average='macro')
    for kind in ['MLP', 'CNN', 'LSTM']:
        m, ep = train_nn(kind, Xtr, ytr, Xv, yv, k); res[kind] = f1_score(yte, pred_nn(kind, m, Xte), average='macro'); res[kind + '_epochs'] = ep
    lr = LogisticRegression(max_iter=1000).fit(np.hstack([m1.predict_proba(Xv), m2.predict_proba(Xv)]), yv)
    res['Late fusion'] = f1_score(yte, lr.predict(np.hstack([m1.predict_proba(Xte), m2.predict_proba(Xte)])), average='macro')
    # ---- R-CV with scaler and SMOTE inside each training fold ----
    feats2 = prep.drop_zero_variance(df, feats)
    X = df[feats2].values.astype(np.float32); y = LabelEncoder().fit_transform(df['class'])
    for mn in ['RF', 'XGBoost']:
        s = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            sc = StandardScaler().fit(X[tr]); Xa, ya = SMOTE(random_state=SEED, k_neighbors=min(5, np.bincount(y[tr]).min() - 1)).fit_resample(sc.transform(X[tr]), y[tr])
            mdl = rf() if mn == 'RF' else xgb(k); mdl.fit(Xa, ya); s.append(f1_score(y[te], mdl.predict(sc.transform(X[te])), average='macro'))
        res[mn + ' R-CV mean'] = float(np.mean(s)); res[mn + ' R-CV sd'] = float(np.std(s, ddof=1)); res[mn + ' R-CV folds'] = ';'.join(f'{v:.4f}' for v in s)
    rows.append(res); print(f'[{time.time() - t0:5.0f}s]', {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in res.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'table4_reimplementation.csv'), index=False)
import sklearn, xgboost, imblearn
json.dump(dict(torch=torch.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__, imblearn=imblearn.__version__, numpy=np.__version__),
          open(os.path.join(OUT, 'table4_versions.json'), 'w'))
print('done')
