"""
(1) Figure 3: SHAP for XGBoost on Net-B, original single-split protocol (SMOTE on the whole set, 70/10/20),
    explained on REAL (non-synthetic) test rows only.
(2) Section 5.5: telemetry dynamics under B-CV with every fold kept (sample SD, ddof = 1).
Usage: python shap_sd.py Dataset_T-ITS.csv preprocessing.py exp.py OUTDIR
"""
import sys, types, os, json
import numpy as np, pandas as pd, shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
DATA, PREP, EXP, OUT = sys.argv[1:5]
prep = types.ModuleType('prep'); prep.__dict__['__file__'] = PREP
exec(open(PREP).read().split("if __name__")[0], prep.__dict__)
segs = prep.load_and_split(DATA)

# ---- (1) SHAP ----
nb = prep.clean(segs[("net", "B")], prep.NET_B_FEATURES)
X, y, scaler, le, feats = prep.encode_and_scale(nb, prep.NET_B_FEATURES)
n0 = len(y)
Xs, ys = prep.apply_smote(X, y)                     # imblearn keeps the original rows first
idx = np.arange(len(ys))
i_tr, i_te = train_test_split(idx, test_size=0.2, stratify=ys, random_state=42)
i_tr, i_v = train_test_split(i_tr, test_size=0.1 / 0.8, stratify=ys[i_tr], random_state=42)
assert np.allclose(Xs[:n0], X)
m = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, tree_method='hist', random_state=42, n_jobs=2, eval_metric='logloss')
m.fit(Xs[i_tr], ys[i_tr])
real_te = i_te[i_te < n0]
print('Net-B XGBoost test macro-F1 (all test rows / real rows):',
      round(f1_score(ys[i_te], m.predict(Xs[i_te]), average='macro'), 4), round(f1_score(ys[real_te], m.predict(Xs[real_te]), average='macro'), 4), 'real test rows', len(real_te))
sv = shap.TreeExplainer(m).shap_values(Xs[real_te])
imp = pd.DataFrame({'feature': feats, 'mean_abs_shap': np.abs(sv).mean(0)}).sort_values('mean_abs_shap', ascending=False)
imp['share'] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
imp.to_csv(os.path.join(OUT, 'fig3_shap_netB.csv'), index=False); print(imp.head(10).round(4).to_string())

# ---- (2) telemetry dynamics, per fold ----
G = {}
src = open(EXP).read(); src = src[:src.find("if __name__=='__main__':")]
src = src.replace("segs=pickle.load(open('segs.pkl','rb'))", "segs=None")
exec(src, G)
T = G['clean'](segs[('tel', 'T1')], G['T1']); keepT = [c for c in G['T1'] if c not in G['T1_ID']]
cT = sorted(T['class'].unique()); yT = T['class'].map({c: i for i, c in enumerate(cT)}).values
rows = []
for w in [5, 10, 20]:
    D = T.copy(); cols = []
    for c in ["height", "x_speed", "y_speed", "z_speed", "pitch", "roll", "yaw", "distance"]:
        g = T.groupby('class', sort=False)[c]
        D[c + '_std'] = g.transform(lambda s: s.rolling(w, min_periods=1).std().fillna(0))
        D[c + '_rng'] = g.transform(lambda s: s.rolling(w, min_periods=1).max() - s.rolling(w, min_periods=1).min())
        D[c + '_dabs'] = g.transform(lambda s: s.diff().abs().fillna(0).rolling(w, min_periods=1).mean())
        cols += [c + '_std', c + '_rng', c + '_dabs']
    X = D[keepT + cols].values.astype(np.float32); s = []
    for tr, te in G['blocked_folds'](yT, None, purge=w):
        mm = G['models']()['GBDT']; mm.fit(X[tr], yT[tr]); s.append(f1_score(yT[te], mm.predict(X[te]), average='macro'))
    s = np.array(s); rows.append(dict(W=w, mean=s.mean(), sd_ddof0=s.std(), sd_ddof1=s.std(ddof=1), folds=';'.join(f'{v:.4f}' for v in s)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'telemetry_dynamics_perfold.csv'), index=False)
