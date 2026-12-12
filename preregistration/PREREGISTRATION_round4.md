# Round 4: decision rules fixed before opening UAV-NIDD (written 2026-12-07, before any file of the dataset was read)

1. Primary case: the "UAV case" (compromised UAV). The access-point and GCS cases are secondary and reported in a supplement table.
2. Unit of grouping for group CV, in order of preference: (a) an explicit capture/session/file identifier column; (b) the source file inside the zip archive; (c) contiguous runs of a timestamp split at gaps > 300 s (same rule as for the Hassler data). The first available level is used; no other grouping is tried.
3. Blocked CV: if a timestamp or packet order exists, the same chronologically blocked, purged 5-fold scheme as for Net-A (W = 20 purge); otherwise blocked CV is reported as not possible.
4. Single-feature probe: depth-3 tree per feature, random stratified 5-fold, macro-F1. A feature is flagged as a likely artefact if it reaches macro-F1 >= 0.95 on its own AND is an identifier, address, port, counter, timestamp-derived or capture-setting field. Threshold 0.95 fixed now.
5. Cleaned set: drop identifiers (IP/MAC addresses, ports, flow/connection ids), absolute timestamps, sequence/ID counters and capture settings, chosen from the column names before any model is fitted.
6. Models: Random Forest (200 trees, min leaf 2, balanced) and HistGradientBoosting (200 it., depth 6, lr 0.1, balanced), seed 42, as in the paper.
7. Reported quantity across datasets: only the gap R-CV minus blocked/group CV within each dataset; absolute scores are not compared with the Hassler data.
8. Every outcome is reported, including "no evidence of leakage"; if an attack class lives in a single group, group CV for it is reported as degenerate (a design finding).
9. Checks before analysis: licence of the repository/Figshare record; row and class counts against the published paper (Hadi et al., IEEE TNSE 2025), as far as the paper states them.

# XGBoost sensitivity grid (Net-A + temporal, original 70/10/20 split, seed 42), fixed now
subsample {0.8, 1.0} x colsample_bytree {0.8, 1.0} x n_estimators {200, 500} x max_depth {6, 8} x learning_rate {0.1, 0.3} x scaling {StandardScaler as original, none}
= 64 configurations; early stopping variant: n_estimators 1000 with early stopping on the validation split (never test), for each of the 32 non-n_estimators combinations.
Plus split/seed variance: the default configuration over seeds 0-9 for the split and model.
Report min/median/max and the count >= 0.960. The headline 0.934 is not changed.

# Session-1 splice (expected null, stated now)
Inside session 1 (DoS flights 0-2, replay flights 0-1), train DoS-vs-replay GBDT with window features on all but the host flight and donor flight, splice 200 DoS frames into a held-out replay flight; control: splice 200 frames from another replay flight of session 1. Expected: inserted DoS frames are flagged as DoS at about the control rate (no better than flight identity).

# Deviations recorded during round 4 (after the rules above, before any UAV-NIDD cross-validation result was seen)
- Classes with fewer than 50 rows are dropped (UAV case: Reconnaissance, 6 rows; AP case: Reconnaissance, 40 rows).
- At most 20,000 rows per class, thinned systematically in recording order, for computational cost.
- Jamming (UAV case): its timestamps step backwards in 20,799 of 41,599 steps, so rule (c) is meaningless for it; treated as one capture (one frame-number sequence).
- GCS case: flow-level records with no timestamp; one group (the file), blocked CV in file order.
- The 12-class single-feature probe cannot exceed about 8/12 macro-F1 with a depth-3 tree, so a one-vs-rest probe per class was added (same tree, binary F1 of the class).
- Session-1 splice: only two replay flights exist in session 1, so the host is a DoS flight and the control inserts DoS frames from another DoS flight (roles swapped).

# Round-4 revision after review (before any re-run)
- Text columns were not decoded under pandas 3 (string dtype); fixed, and category codes are now sorted. All UAV-NIDD runs repeated.
- Exact duplicate rows are removed before analysis (the normal recordings appear two or three times).
- Forward-chaining (4 folds) added; a sensitivity run thins with 20 contiguous blocks instead of systematic thinning.
- Because column names are misaligned, a strict cleaned set also drops, by content, columns with address-like values (> 1%) or a unique-value ratio above 0.05 (counters, clocks).
- Backward timestamp steps also delimit captures (no class except jamming has a gap > 300 s); added after opening the data.
