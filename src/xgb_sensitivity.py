"""Round 4: sensitivity of the re-implemented XGBoost on Net-A + temporal features to settings the original
description does not give. Grid fixed in PREREGISTRATION.md before running. The headline value (0.934) is not changed.
Usage: python xgb_sensitivity.py Dataset_T-ITS.csv preprocessing.py exp.py OUTDIR
"""
import sys, types, itertools, json, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import xgboost, sklearn

DATA, PREP, EXP, OUT = sys.argv[1:5]
prep = types.ModuleType('prep'); prep.__dict__['__file__'] = PREP
exec(open(PREP).read().split("if __name__")[0], prep.__dict__)
segs = prep.load_and_split(DATA)
G = {}; src = open(EXP).read(); src = src[:src.find('def models')]
exec('\n'.join(l for l in src.split('\n') if 'pickle.load' not in l), G)
aw = G['window_feats'](prep.clean(segs[("net", "A")], prep.NET_A_FEATURES))
feats = prep.NET_A_FEATURES + G['TEMP']

# original preprocessing: zero-variance drop, label encoding, StandardScaler and SMOTE on the whole sub-dataset
X, y, scaler, le, fcols = prep.encode_and_scale(aw, feats)
Xs, ys = prep.apply_smote(X, y)
Xraw = scaler.inverse_transform(Xs)            # same rows without scaling (the 'none' scaling arm)

def split(Xa, ya, seed):
    return prep.split_data(Xa, ya, random_state=seed)

def fit_score(params, scaled, seed_split=42, seed_model=42, early=False):
    Xa = Xs if scaled else Xraw
    Xtr, Xv, Xte, ytr, yv, yte = split(Xa, ys, seed_split)
    kw = dict(tree_method='hist', random_state=seed_model, n_jobs=4, eval_metric='mlogloss')
    if early:
        m = XGBClassifier(n_estimators=1000, early_stopping_rounds=20, **params, **kw)
        m.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)       # validation split only, never the test split
        n_used = int(m.best_iteration) + 1
    else:
        m = XGBClassifier(**params, **kw); m.fit(Xtr, ytr); n_used = params['n_estimators']
    return f1_score(yte, m.predict(Xte), average='macro'), n_used

rows = []; t0 = time.time()
grid = dict(subsample=[0.8, 1.0], colsample_bytree=[0.8, 1.0], max_depth=[6, 8], learning_rate=[0.1, 0.3])
for vals in itertools.product(*grid.values()):
    base = dict(zip(grid, vals))
    for scaled in [True, False]:
        for n in [200, 500]:
            f, nu = fit_score(dict(base, n_estimators=n), scaled)
            rows.append(dict(base, n_estimators=n, scaling='standard' if scaled else 'none', early_stopping=False, n_trees=nu, macro_f1=f))
        f, nu = fit_score(base, scaled, early=True)
        rows.append(dict(base, n_estimators=1000, scaling='standard' if scaled else 'none', early_stopping=True, n_trees=nu, macro_f1=f))
    print(f'[{time.time()-t0:5.0f}s] {base}', flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/xgb_sensitivity_grid.csv', index=False)

# comparison scale: default re-implementation settings over split seeds and model seeds 0-9
default = dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8)
V = []
for s in range(10):
    V.append(dict(kind='split seed', seed=s, macro_f1=fit_score(default, True, seed_split=s)[0]))
    V.append(dict(kind='model seed', seed=s, macro_f1=fit_score(default, True, seed_model=s)[0]))
V = pd.DataFrame(V); V.to_csv(f'{OUT}/xgb_seed_variance.csv', index=False)

summ = dict(n_configs=len(R), min=R.macro_f1.min(), median=R.macro_f1.median(), max=R.macro_f1.max(),
            n_at_or_above_0960=int((R.macro_f1.round(3) >= 0.960).sum()),
            grid_main=dict(n=int((~R.early_stopping).sum()), min=R[~R.early_stopping].macro_f1.min(), max=R[~R.early_stopping].macro_f1.max()),
            grid_early=dict(n=int(R.early_stopping.sum()), min=R[R.early_stopping].macro_f1.min(), max=R[R.early_stopping].macro_f1.max()),
            split_seed=dict(mean=V[V.kind == 'split seed'].macro_f1.mean(), sd=V[V.kind == 'split seed'].macro_f1.std(ddof=1),
                            min=V[V.kind == 'split seed'].macro_f1.min(), max=V[V.kind == 'split seed'].macro_f1.max()),
            model_seed=dict(mean=V[V.kind == 'model seed'].macro_f1.mean(), sd=V[V.kind == 'model seed'].macro_f1.std(ddof=1),
                            min=V[V.kind == 'model seed'].macro_f1.min(), max=V[V.kind == 'model seed'].macro_f1.max()),
            versions=dict(xgboost=xgboost.__version__, sklearn=sklearn.__version__))
json.dump(summ, open(f'{OUT}/xgb_sensitivity_summary.json', 'w'), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
print(R.sort_values('macro_f1').tail(5).to_string())
