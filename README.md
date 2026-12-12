# Recording-Session Artefacts in a Cyber-Physical UAV Intrusion Detection Benchmark

Code, configuration files, pre-specification files and result tables for the paper

> M. M. Mahdi Sherazi, G. H. Alashour and H. A. Hashim, "Recording-Session Artefacts in a Cyber-Physical UAV Intrusion Detection Benchmark: A Leakage-Aware Re-Evaluation" (under review).

The code re-evaluates intrusion detection on the cyber-physical UAV dataset of Hassler et al. under random, blocked, forward-chaining and leave-capture-out cross-validation, runs single-feature and platform probes, and applies the same configuration-driven leakage audit to UAV-NIDD.

## Data (not included)

No dataset is redistributed here. Download them from their original sources:

| Dataset | Source | Used as |
|---|---|---|
| Cyber-physical UAV dataset (Hassler et al.) | `Dataset_T-ITS.csv` from https://github.com/uamughal/UAVs-Dataset-Under-Normal-and-Cyberattacks (also on IEEE DataPort, doi:10.21227/6f22-py65); SHA-256 starts `cae41d8cd6107f7e` | main analysis |
| UAV-NIDD (Hadi et al.) | https://github.com/CyberSaR-KAUST/UAV-Intrusion-Detection-Dataset, commit `1d69488` | external application of the audit |

## Environment

Python 3.11 or later; see `requirements.txt`. The paper's results were produced with scikit-learn 1.9, XGBoost 3.4, PyTorch 2.15, imbalanced-learn 0.14 and SHAP 0.54. Seeds are fixed in the scripts (42 for the tree models; 0, 1, 2 for the neural models).

## Layout

```
src/            analyses of the main dataset (each script parses Dataset_T-ITS.csv itself)
  preprocessing.py, exp.py, exp2.py   schema-aware parser, feature lists, window features, models
  reanalysis_extra.py                 R-CV, B-CV, FC, LCO, chance levels, binary task (Tables 5, 7)
  table4_reimpl.py                    six-family benchmark on a single 70/10/20 split (Table 4)
  xgb_sensitivity.py                  XGBoost settings grid and split seeds (Appendix Table A1)
  round2_checks.py, shap_sd.py        single-feature probes, SHAP on Net-B (Figure 3)
  session_tests.py                    session-controlled tests (Table 8)
  injection_test.py                   mixed-window injection test (Table 9)
  session1_splice.py                  same-session splice test (Appendix Table A2)
  export_netA.py                      tidy Net-A table with capture ids, input to the audit
  neural_protocols.py                 MLP, 1D-CNN and LSTM under the four protocols (Table 11)
  positive_attempts.py                flight-invariance filter, flight-balanced weights, baselines (Table 12)
audit/          configuration-driven leakage audit
  leakage_audit.py                    one script, all dataset-specific settings in a JSON config
  prepare_uavnidd.py                  converts the released UAV-NIDD tables to tidy CSVs
  configs/                            the configs used in the paper (Net-A and UAV-NIDD cases; Table 10, Table A3)
preregistration/  rules written down before the corresponding runs, with later deviations stated
results/          the CSV/JSON outputs reported in the paper
```

## Running

```bash
D=path/to/Dataset_T-ITS.csv
# main re-analysis (Tables 5 and 7, protocol figures)
python src/reanalysis_extra.py $D src/exp.py src/preprocessing.py
# Table 4 and Appendix Table A1
python src/table4_reimpl.py     $D src/preprocessing.py src/exp.py out/
python src/xgb_sensitivity.py   $D src/preprocessing.py src/exp.py out/
# probes, session-controlled, injection and splice tests
python src/round2_checks.py     $D src/exp.py src/preprocessing.py out/
python src/session_tests.py     $D src/exp.py src/preprocessing.py
python src/injection_test.py    $D src/exp.py src/preprocessing.py out/
python src/session1_splice.py   $D src/exp.py src/preprocessing.py out/
# neural models (seeds 0,1,2; at most 30 epochs) and remedies under leave-capture-out
python src/neural_protocols.py  $D src/exp.py src/preprocessing.py out/ 0,1,2 30
FIXED_EPOCHS=15 python src/neural_protocols.py $D src/exp.py src/preprocessing.py out_fixed/ 0,1,2 30 MLP,CNN
python src/positive_attempts.py $D src/exp.py src/preprocessing.py out/

# leakage audit
mkdir -p data
python src/export_netA.py $D src/exp.py src/preprocessing.py data/netA_tidy.csv
python audit/prepare_uavnidd.py path/to/extracted_UAV-NIDD_csvs data/
for c in audit/configs/*.json; do python audit/leakage_audit.py $c out/audit/; done
```

The neural-model run takes about two hours on two CPU cores; everything else runs in minutes.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences and are not part of this repository.
