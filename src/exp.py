import pickle,sys,json,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
segs=pickle.load(open('segs.pkl','rb'))
VALID={'benign','DoS attack','Replay','evil_twin','FDI','DoS'}
NET_A=["frame.len","frame.protocols","wlan.duration","wlan.frag","wlan.seq","llc.type","ip.hdr_len","ip.len","ip.id","ip.flags","ip.ttl","ip.proto","ip.src","ip.dst","tcp.srcport","tcp.dstport","tcp.seq_raw","tcp.ack_raw","tcp.hdr_len","tcp.flags","tcp.window_size","tcp.options","udp.srcport","udp.dstport","udp.length","data.data","data.len","wlan.fc.type","wlan.fc.subtype","time_since_last_packet"]
NET_A_ID=["wlan.seq","ip.id","ip.src","ip.dst","tcp.srcport","tcp.dstport","tcp.seq_raw","udp.srcport","udp.dstport","data.data"]
NET_B=["frame.len","wlan.duration","wlan.frag","wlan.seq","wlan.fc.type","wlan.fc.subtype","wlan.flags","wlan.fcs","wlan.fcs.status","wlan.qos","wlan.qos.priority","wlan.qos.ack","wlan.ccmp.extiv","wlan.wep.key","data.len","radiotap.hdr_length","radiotap.antenna_signal","radiotap.signal_quality","radiotap.channel.flags.ofdm","radiotap.channel.flags.cck","wlan_radio.datarate","wlan_radio.channel","wlan_radio.frequency","wlan_radio.signal_strength","wlan_radio.noise_level","wlan_radio.snr","wlan_radio.preamble"]
NET_B_ID=["wlan.seq","wlan.fcs","wlan.ccmp.extiv","radiotap.hdr_length","radiotap.antenna_signal","radiotap.signal_quality","wlan_radio.channel","wlan_radio.frequency","wlan_radio.signal_strength"]
T1=["height","x_speed","y_speed","z_speed","pitch","roll","yaw","temperature","distance","barometer","flight_time","battery","mp_distance_x","mp_distance_y","mp_distance_z"]
T1_ID=["barometer","battery","flight_time","temperature"]
TEMP=["iat_mean","iat_std","iat_min","iat_max","pkt_rate","seq_unique_ratio","seq_delta_mean","seq_delta_std","flen_mean","flen_std","ipid_unique_ratio"]
W=20
def clean(df,cols):
    df=df[df['class'].isin(VALID)].copy();df['class']=df['class'].replace({'DoS':'DoS attack'})
    df[cols]=df[cols].apply(pd.to_numeric,errors='coerce');df=df.dropna(subset=cols).reset_index(drop=True);return df
def window_feats(df):
    out={k:np.zeros(len(df)) for k in TEMP};pos=0
    for c,g in df.groupby('class',sort=False):  # per capture, in capture order
        iat=g["time_since_last_packet"].values;seq=g["wlan.seq"].values;fl=g["frame.len"].values;ip=g["ip.id"].values
        idx=g.index.values
        for j in range(len(g)):
            lo=max(0,j-W+1);a=iat[lo:j+1];s=seq[lo:j+1];i=idx[j]
            out["iat_mean"][i]=a.mean();out["iat_std"][i]=a.std();out["iat_min"][i]=a.min();out["iat_max"][i]=a.max()
            tt=a.sum();out["pkt_rate"][i]=len(a)/tt if tt>0 else 0
            out["seq_unique_ratio"][i]=len(np.unique(s))/len(s);d=np.diff(s)
            out["seq_delta_mean"][i]=d.mean() if len(d) else 0;out["seq_delta_std"][i]=d.std() if len(d)>1 else 0
            f=fl[lo:j+1];out["flen_mean"][i]=f.mean();out["flen_std"][i]=f.std()
            out["ipid_unique_ratio"][i]=len(np.unique(ip[lo:j+1]))/(j+1-lo)
    for k in TEMP:df[k]=out[k]
    return df
def models():
    return {"RF":RandomForestClassifier(n_estimators=200,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=42),
            "GBDT":HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.1,class_weight='balanced',random_state=42)}
def blocked_folds(y,groups_order,k=5,purge=W):
    # contiguous blocks within each class capture (rows assumed in capture order per class)
    n=len(y);fold=np.zeros(n,int);
    for c in np.unique(y):
        ix=np.where(y==c)[0];b=np.array_split(ix,k)
        for f,bb in enumerate(b):fold[bb]=f
    res=[]
    for f in range(k):
        te=np.where(fold==f)[0];trmask=fold!=f
        for c in np.unique(y):
            ix=np.where((y==c)&(fold==f))[0]
            if len(ix)==0:continue
            lo,hi=ix.min(),ix.max();cls=np.where(y==c)[0]
            near=cls[((cls>=lo-purge)&(cls<lo))|((cls>hi)&(cls<=hi+purge))];trmask[near]=False
        res.append((np.where(trmask)[0],te))
    return res
def evaluate(X,y,classes,protocol,tag):
    if protocol=='random':folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
    else:folds=blocked_folds(y,None)
    rows=[];cms={}
    for mn in models():
        acc=[];f1=[];pc=[];cm=np.zeros((len(classes),)*2,int)
        for tr,te in folds:
            m=models()[mn];m.fit(X[tr],y[tr]);p=m.predict(X[te])
            acc.append(accuracy_score(y[te],p));f1.append(f1_score(y[te],p,average='macro'))
            pc.append(f1_score(y[te],p,average=None,labels=range(len(classes))));cm+=confusion_matrix(y[te],p,labels=range(len(classes)))
        pc=np.array(pc)
        r=dict(set=tag,protocol=protocol,model=mn,acc=np.mean(acc),acc_sd=np.std(acc),f1=np.mean(f1),f1_sd=np.std(f1))
        for i,c in enumerate(classes):r[f"f1_{c}"]=pc[:,i].mean();r[f"f1sd_{c}"]=pc[:,i].std()
        rows.append(r);cms[(tag,protocol,mn)]=cm.tolist()
        print(json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()}),flush=True)
    return rows,cms
def stump(X,y,names,protocol):
    # best single feature, depth-2 tree
    best=[]
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y)) if protocol=='random' else blocked_folds(y,None)
    for j,nm in enumerate(names):
        s=[]
        for tr,te in folds:
            t=DecisionTreeClassifier(max_depth=3,class_weight='balanced',random_state=0).fit(X[tr][:,[j]],y[tr]);s.append(f1_score(y[te],t.predict(X[te][:,[j]]),average='macro'))
        best.append((np.mean(s),nm))
    best.sort(reverse=True);return best[:5]
if __name__=='__main__':
    allrows=[];allcm={};stumps={}
    A=clean(segs[('net','A')],NET_A);A=window_feats(A)
    B=clean(segs[('net','B')],NET_B)
    T=clean(segs[('tel','T1')],T1)
    def enc(df):
        classes=sorted(df['class'].unique());y=df['class'].map({c:i for i,c in enumerate(classes)}).values;return y,classes
    sets={}
    yA,cA=enc(A);yB,cB=enc(B);yT,cT=enc(T)
    keepA=[c for c in NET_A if c not in NET_A_ID]
    sets['netA_full']=(A[NET_A].values,yA,cA,NET_A)
    sets['netA_full+temp']=(A[NET_A+TEMP].values,yA,cA,NET_A+TEMP)
    sets['netA_clean']=(A[keepA].values,yA,cA,keepA)
    sets['netA_clean+temp']=(A[keepA+TEMP].values,yA,cA,keepA+TEMP)
    keepB=[c for c in NET_B if c not in NET_B_ID]
    sets['netB_full']=(B[NET_B].values,yB,cB,NET_B);sets['netB_clean']=(B[keepB].values,yB,cB,keepB)
    keepT=[c for c in T1 if c not in T1_ID]
    sets['telT1_full']=(T[T1].values,yT,cT,T1);sets['telT1_clean']=(T[keepT].values,yT,cT,keepT)
    for tag,(X,y,c,nm) in sets.items():
        X=X.astype(np.float32)
        for prot in ['random','blocked']:
            r,cm=evaluate(X,y,c,prot,tag);allrows+=r;allcm.update({str(k):v for k,v in cm.items()})
            if tag.endswith('full') or tag.endswith('clean'):stumps[f"{tag}|{prot}"]=stump(X,y,nm,prot);print(tag,prot,stumps[f"{tag}|{prot}"],flush=True)
    pd.DataFrame(allrows).to_csv('rigorous_results.csv',index=False)
    json.dump({'cm':allcm,'stumps':stumps,'classes':{'A':cA,'B':cB,'T':cT},'n':{'A':len(A),'B':len(B),'T':len(T)}},open('rigorous_extra.json','w'),indent=1)
    A.to_pickle('A.pkl')
