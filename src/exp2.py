import sys;sys.argv=['x'];exec(open('exp.py').read().split("if __name__=='__main__':")[0])
import pandas as pd,numpy as np,json
out={}
A0=clean(segs[('net','A')],NET_A)
keepA=[c for c in NET_A if c not in NET_A_ID]
classes=sorted(A0['class'].unique());y=A0['class'].map({c:i for i,c in enumerate(classes)}).values
def gb():return HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.1,class_weight='balanced',random_state=42)
def run(X,y,purge,binary=False):
    f=[];
    for tr,te in blocked_folds(y,None,purge=purge):
        m=gb().fit(X[tr],y[tr]);f.append(f1_score(y[te],m.predict(X[te]),average='macro'))
    return float(np.mean(f)),float(np.std(f))
sens=[]
for w in [5,10,20,50,100,200]:
    W=w;A=window_feats(A0.copy())
    X=A[keepA+TEMP].values.astype(np.float32)
    mu,sd=run(X,y,purge=w);
    yb=(A['class']!='benign').astype(int).values
    mub,sdb=run(X,yb,purge=w)
    Xr=A[TEMP].values.astype(np.float32);mut,sdt=run(Xr,y,purge=w)
    sens.append(dict(W=w,f1=mu,sd=sd,f1_binary=mub,sd_binary=sdb,f1_temporal_only=mut,sd_temporal_only=sdt));print(sens[-1],flush=True)
W=20
# baseline binary w/o temporal
yb=(A0['class']!='benign').astype(int).values
print('binary clean no temp',run(A0[keepA].values.astype(np.float32),yb,purge=20))
out['netA_window_sensitivity']=sens
# telemetry rolling features (clean dynamic only)
T=clean(segs[('tel','T1')],T1);keepT=[c for c in T1 if c not in T1_ID]
cT=sorted(T['class'].unique());yT=T['class'].map({c:i for i,c in enumerate(cT)}).values
def tel_roll(T,w):
    D=T.copy();cols=[]
    for c in ["height","x_speed","y_speed","z_speed","pitch","roll","yaw","distance"]:
        g=T.groupby('class',sort=False)[c]
        D[c+'_std']=g.transform(lambda s:s.rolling(w,min_periods=1).std().fillna(0))
        D[c+'_rng']=g.transform(lambda s:s.rolling(w,min_periods=1).max()-s.rolling(w,min_periods=1).min())
        D[c+'_dabs']=g.transform(lambda s:s.diff().abs().fillna(0).rolling(w,min_periods=1).mean())
        cols+=[c+'_std',c+'_rng',c+'_dabs']
    return D,cols
tel=[]
for w in [5,10,20]:
    D,cols=tel_roll(T,w);X=D[keepT+cols].values.astype(np.float32);mu,sd=run(X,yT,purge=w);tel.append(dict(W=w,f1=mu,sd=sd));print('tel',tel[-1],flush=True)
out['telT1_rolling']=tel
# platform probe on merged telemetry: T1 vs T2 separability
MAP={"height":"h","x_speed":"vgx","y_speed":"vgy","z_speed":"vgz","pitch":"pitch","roll":"roll","yaw":"yaw","temperature":"templ","barometer":"baro","battery":"bat"}
t1=clean(segs[('tel','T1')],list(MAP));t2=clean(segs[('tel','T2')],list(MAP.values()))
M=np.vstack([t1[list(MAP)].values,t2[list(MAP.values())].values]).astype(np.float32);plat=np.r_[np.zeros(len(t1)),np.ones(len(t2))].astype(int)
best=[]
for j,nm in enumerate(MAP):
    s=[]
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(M,plat):
        t=DecisionTreeClassifier(max_depth=3,random_state=0).fit(M[tr][:,[j]],plat[tr]);s.append(f1_score(plat[te],t.predict(M[te][:,[j]]),average='macro'))
    best.append((float(np.mean(s)),nm))
best.sort(reverse=True);out['platform_probe']=best;print(best)
out['n_merged']={'T1':len(t1),'T2':len(t2)}
json.dump(out,open('rigorous_extra2.json','w'),indent=1)
