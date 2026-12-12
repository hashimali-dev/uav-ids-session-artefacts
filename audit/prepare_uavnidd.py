"""Dataset-specific conversion of UAV-NIDD (github.com/CyberSaR-KAUST/UAV-Intrusion-Detection-Dataset, commit 1d69488)
into tidy tables for leakage_audit.py. This is the only UAV-NIDD-specific code; the audit itself is configured by JSON.
Usage: python prepare_uavnidd.py DIR_WITH_EXTRACTED_CSVS OUTDIR
Capture rule: within each class, a new capture starts at a gap > 300 s (fixed in PREREGISTRATION.md) or at a backward
step of the timestamp (deviation, added after opening the data). The column labelled frame.time_relative holds Unix timestamps in the UAV and access-point files.
Exception (recorded deviation): the UAV-case jamming records alternate between two clocks, so the rule would split them
into ~20,800 pieces; they are kept as one group (two interleaved streams). The ground-station file has no timestamp: one group."""
import sys, os, numpy as np, pandas as pd
SRC, OUT = sys.argv[1], sys.argv[2]

def captures(df, tcol):
    t = pd.to_numeric(df[tcol], errors='coerce'); grp = np.empty(len(df), dtype=object)
    for c, idx in df.groupby('Label', sort=False).groups.items():
        tt = t.loc[idx].values; d = np.diff(tt, prepend=tt[0]); k = np.cumsum((d > 300) | (d < 0))
        grp[np.asarray(idx)] = [f'{c}_{v}' for v in k]
    return grp

U = pd.read_csv(os.path.join(SRC, 'UAV-Case1-Label.csv'), low_memory=False, encoding='latin-1')
U = U[U['Label'].notna()].reset_index(drop=True)
U['capture'] = captures(U, 'frame.time_relative'); U.loc[U['Label'] == 'Jamming', 'capture'] = 'Jamming_0'
U.to_csv(os.path.join(OUT, 'uavnidd_uav_tidy.csv'), index=False)

AP = pd.read_csv(os.path.join(SRC, 'Access_Point_Case2_Label.csv'), low_memory=False, encoding='latin-1')
AP = AP.rename(columns={'Normal': 'Label', 'ï»¿frame.encap_type': 'frame.encap_type'})   # label column is headed "Normal"; BOM in first header
AP['capture'] = captures(AP, 'frame.time_relative')
AP.to_csv(os.path.join(OUT, 'uavnidd_ap_tidy.csv'), index=False)

GC = pd.read_csv(os.path.join(SRC, 'GSC_Case3_Label_.csv'), low_memory=False, encoding='latin-1').rename(columns={'label': 'Label'})
GC['capture'] = 'file'
GC.to_csv(os.path.join(OUT, 'uavnidd_gcs_tidy.csv'), index=False)
for n, d in [('uav', U), ('ap', AP), ('gcs', GC)]: print(n, d.shape, d.groupby('Label')['capture'].nunique().to_dict())
