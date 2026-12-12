# Round 5 pre-specification (pre-registration file) (written 2026-12-08, before any round-5 run)

## A. Neural models under the four protocols
- Models: MLP (512-256-128, dropout 0.3), 1D-CNN over the feature vector (32/64/128 filters, kernel 3), bidirectional LSTM (64 units per direction) over the current row and the previous 15 rows of the same capture (zero padding for the first 15 rows; every model is scored on the same test rows). Deviation from the original benchmark's 8-step LSTM over shuffled rows: sequences here are genuine within-capture sequences.
- Data: Net-A cleaned, Net-A cleaned + window features, Tel-T1 cleaned; folds identical to the tree analyses (R-CV 5, B-CV 5, FC 4, LCO 3). Purge 20 rows for MLP/CNN as for trees; for the LSTM 35 rows with window features (16 + 20 - 1) and 16 without.
- LSTM under R-CV necessarily sees test-fold neighbours inside its sequences; reported as a demonstration of that leakage, not as a comparable score.
- Training: Adam 1e-3, batch 256, at most 30 epochs, class-weighted cross-entropy, scaler and class weights fitted on the training rows minus validation rows.
- Inner validation: R-CV, stratified random 10% of the training fold; B-CV and FC, per class the last 10% (at least 50 rows) of the last contiguous training run, with the PURGE rows before it removed from training; LCO, per class the last training capture when the class has at least two training captures, otherwise the last 10% with a purge. If any class has fewer than 20 validation rows, no early stopping: 15 epochs on all training rows.
- Early stopping: patience 5 on validation macro-F1. Seeds 0, 1, 2 for every cell; report the fold mean per seed, then mean and SD over seeds; never best-of-seeds; no significance tests.
- Question: does the R-CV to B-CV/FC/LCO drop seen for trees also hold for neural models? "Holds" = neural B-CV, FC and LCO means all at least 0.10 below their R-CV mean on Net-A cleaned + window and on Tel-T1 cleaned.

## B. Positive attempts (GBDT, LCO folds of Net-A cleaned + window features and Tel-T1 cleaned)
- B1 flight-invariance filter: within each LCO training split, for each class with at least two training flights, score each feature by the balanced accuracy of a depth-3 tree that identifies the flight from that feature alone, using blocked within-flight splits (first half vs second half of each flight, 20-row purge, both directions averaged). Drop a feature if, in any class, balanced accuracy exceeds 1/n_flights + 0.20. This measures flight invariance, not session invariance; class is nested in session, so between-class session differences cannot be removed by it.
- Control: drop the same number of randomly chosen features (20 draws, seed 0-19), mean reported.
- B2 flight-balanced weights: sample weight = balanced class weight x (n_rows_of_class / (n_flights_of_class x n_rows_of_flight)), from the training fold only.
- Improvement criterion: mean LCO macro-F1 at least 0.02 above the cleaned baseline and higher in at least 2 of 3 folds; otherwise reported as no improvement.
- Reference-baseline table: majority class, stratified dummy, best single session-identifying feature, GBDT cleaned, GBDT cleaned + window, B1, B2, under LCO.

## Deviations added after the runs (2026-12-09)
- Reference baseline "best single session-identifying feature" was implemented as the feature with the highest flight-identification score of the B1 filter in each training split.
- Sensitivity run added after review, not pre-specified: MLP and 1D-CNN trained for a fixed 15 epochs on all training rows, without early stopping (results in out_fixed/).
