# Handoff: advisor item 6, early detection (rows per app needed)

Written 2026-12-03 for a fresh Claude session. The writing-up session continues separately; this session
runs experiments only. Read `CLAUDE.md`, then `docs/RESEARCH_LOG.md` (especially the 2026-11-29 and 2026-12-02
entries), then this file.

## The advisor's request (verbatim)
> Measure how many rows per app each model needs to reach its final accuracy. Early detection is a practical
> angle reviewers usually appreciate.

The full advisor list and its status are under "Advisor's list" in `docs/RESEARCH_LOG.md`.

## Working agreement with the student (important)
- **Explain the method, what it can and cannot show, and the cost before writing code or running anything,
  and wait for a go-ahead.** The student wants to understand each step before it happens.
- Commit only when asked. Work on branch `leakage-analysis` (pushed to origin). Use `.venv/bin/python -I`
  for `android_baseline/` scripts.
- After results: append a dated entry to `docs/RESEARCH_LOG.md`, add a section to `android_baseline/README.md`,
  and add the numbers (with source and "can say / cannot say") to `paper/FACTS.md` section 6. Do not edit
  `paper/main.tex` prose; the student writes the paper.
- Use careful wording ("consistent with", "not better than"); report app counts and intervals.

## What already exists (no retraining needed for the basic curve)
- Test-time predictions for every sampled test row of every app, app-disjoint folds, each app tested once:
  - `android_baseline/out/transformer/K200/<run>/fold{0..4}/predictions.parquet`, columns
    `row_id, app_id, label, fold, proba, pred`. Runs: `lightgbm_group_raw`, `rf_group_raw`,
    `transformer_group_log`, `transformer_group_minmax` (+ learning-curve `_n250` ... `_n2000`, and
    `*_row_*` for the leaky row split).
  - Default LightGBM (uncapped training): `android_baseline/out/default/predictions_group.parquet`.
  - These are local only (git-ignored); they exist on the student's Mac.
- `row_id` = `app_id:row_idx`. Within an app, `row_idx` follows recording time: it increases with `sweep`
  (one sweep = one snapshot pass over all of the app's threads; checked on `ai.replika.app`, 20 sweeps,
  136 threads). `sweep` and `pid` are in the raw per-app parquet `android_baseline/out/parquet/<label>/<app>.parquet`
  and in `out/sample_row_ids.parquet` (`pid`, `row_idx`; not `sweep`).
- The test rows are the `03_sample.py` sample (up to 2,000 rows per app, stratified by thread, not by time),
  not every raw row. So "first k rows" means the first k *sampled* rows in time order.
- Paired app-level bootstrap code to reuse: `android_baseline/scripts/13_compare.py`.

## Design questions to settle with the student before coding
1. Unit of "early": first k sampled rows in time order (k = 1, 2, 5, 10, 20, 50, 100, 200, all) or first s
   sweeps (s = 1, 2, 3, 5, 10, all). Sweeps are closer to wall-clock time; rows are simpler.
2. Decision rule: majority vote over the first k rows (as in the paper's app-level metric) and/or mean
   probability; ties.
3. "Final accuracy": accuracy using all of an app's test rows. Report the smallest k reaching within 0.5 / 1
   point of it, per model, with app-bootstrap intervals.
4. Apps with fewer than k sampled rows: drop them at that k, or use all their rows. Report counts either way.
5. Caveat to state: models were trained on rows from all times of an app. A model trained only on early rows
   is a different (later) experiment.
6. Optional: the same curve on Kaggle grouped-CV predictions (`runs/grouped_cv/models/*/rep*_fold*/`),
   1,000 time steps per program.

## Expected output
- A script (suggest `android_baseline/scripts/15_early_detection.py`) writing to `out/early_detection/`
  (small CSVs + summary.json, committed) and refusing to overwrite.
- A table/figure: app accuracy vs k for LightGBM, RF, Transformer (log and Min-Max), with intervals.
