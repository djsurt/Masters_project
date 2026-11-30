# Anchor-paper Transformer on the Android PCB dataset: design

Date: 2026-10-24

## Intent

The anchor paper (Ananbeh & Alnozami, 2026) claims its feature-token Transformer beats classical and deep
baselines by up to 32 F1 points. On the paper's own Kaggle data (100 sample identifiers) we showed the score
depends on a leaky row split: 0.9999 F1 under random rows, 0.876 ± 0.042 when whole identifiers are held out.
That dataset is too small to say whether the Transformer is actually any good.

The Android PCB dataset (Alawneh & Alkofahi, Mendeley DOI 10.17632/s87267tpp3.1; 4,222 apps after exclusions)
already has a LightGBM baseline under both a random-row and an app-disjoint split
(`android_baseline/README.md`). This project trains the anchor paper's Transformer on **exactly the same rows,
features and folds** so the two models can be compared like for like, and so the row-vs-app gap can be shown a
second time with the paper's own model.

The thesis question this answers: does the Transformer hold up, and does it beat a tree model, under a fair
evaluation on a larger dataset?

## Goals

1. Train the PyTorch `PaperTransformer` (`malware_detection/pytorch/model.py`) with the paper's hyperparameters
   on the Android sample, under three configurations, five folds each (15 training runs):

   | Config | Split | Scaling |
   |---|---|---|
   | `row_minmax` | random-row 5-fold | Min-Max (paper) |
   | `group_minmax` | app-disjoint 5-fold | Min-Max (paper) |
   | `group_log` | app-disjoint 5-fold | signed log1p, then Min-Max |

2. Report the same metrics as LightGBM (`out/default/metrics.json`): record F1 and balanced accuracy (mean ± SD
   over folds, and pooled), app majority-vote accuracy (overall and per class, balanced), mean per-app correct
   fraction, and its quantiles. Put the Transformer next to LightGBM in one table in `android_baseline/README.md`.
3. Stay within the user's budget: the RunPod job should cost **under about $8** (hard ceiling for the whole
   project is $10–15), leaving room for one rerun.

## Non-goals

- Running the paper's other five baselines (RF, GB, SVM, 1D-CNN, LSTM) on these folds. Possible later.
- Sequence/time-window models, family-disjoint or time-based splits (depend on author metadata).
- Hyperparameter tuning of the Transformer. The paper's settings are used as-is; the point is to test the
  published model, not to build the best one.
- Re-running LightGBM on the full sample. Its stored `out/default/` results are the comparison point (the
  only exception is a capped re-run, see "Budget rule").
- The TensorFlow implementation. PyTorch only (see "Decided").

## Anti-goals (would make this a failure even if it runs)

- **Any difference in data, folds or validation rows from the LightGBM run.** Every fold must have the same test
  rows, the same training rows and the same early-stopping rows as LightGBM, verified by test, not assumed.
- Any information from test rows or inner-validation rows reaching training: scalers are fit on the fold's
  training rows only (excluding inner validation), and early stopping never looks at the test fold.
- Silently changing the paper's model or training setup. Every deviation is written down in the run config and
  the README.
- Overspending: no full RunPod launch before a timing check says the whole job fits the budget.

## Constraints

- Data lives locally: `android_baseline/out/sample_row_ids.parquet` (8,036,891 rows, ≤2,000 per app) and the
  cached feature matrix `android_baseline/out/cache/X.npy` (float32, 101 features, row order = the sample file).
  The default 92-feature set = the 101 in `out/features.json` minus the 9 columns in
  `config/clock_features.json` (`tier1_timestamps` + `tier2_elapsed_time_accumulators`), in the same order
  `04_train.py` uses. These files are git-ignored and ~3 GB, so they must be shipped to RunPod separately.
- Malware is ~64% of rows; the Kaggle data was balanced.
- Local machine is a Mac (no CUDA). The repo `.venv` has torch 2.14.1, pyarrow, lightgbm, sklearn.
- Previous GPU runs used RunPod community RTX 3090 / A5000 pods (~$0.25–0.45/h).
- Run Python that reads the dataset with `-I` (project convention for untrusted data).

## Decided

### Folds (must match LightGBM exactly)

- **App-disjoint split:** `out/default/folds_group.json` lists, per fold, `test_apps`, `train_apps` (the rows
  LightGBM actually fit on) and `inner_val_apps` (its early-stopping set). Rows of each app come from the sample
  file. Use these lists directly.
- **Random-row split:** test folds are the `fold` column of `out/default/predictions_row.parquet` (keyed by
  `row_id`). The inner validation set is `train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=0)`
  exactly as in `04_train.py`, where `tr` is the training indices in the order `StratifiedKFold(5, shuffle=True,
  random_state=0)` yields them. Reconstruct folds with the same code and assert the test rows equal the stored
  `fold` assignment.

### Model and training (paper settings)

- `PaperTransformer(num_features=92)`: shared scalar projection to width 32, sinusoidal feature positions,
  2 encoder blocks, 8 heads, feed-forward width 32, dropout 0.2.
- Adam lr 0.001, betas (0.9, 0.999), eps 1e-7; batch size 64; at most 20 epochs; early stopping on inner
  validation loss, patience 3; evaluate the best-validation-loss checkpoint; threshold 0.5.
- No mixed precision; same determinism flags as `malware_detection/pytorch/train.py`.
- **Class-weighted BCE (user's decision).** Balanced weights `n / (2 * n_class)` computed from the fold's
  training rows, the same formula as `weights()` in `04_train.py`. The inner-validation loss used for early
  stopping and checkpoint selection is weighted the same way (computed from the validation rows' classes, as
  LightGBM's `eval_sample_weight` was). Rationale: malware is 64% of rows; on the paper's balanced data this
  weighting equals plain BCE, so it is the paper's objective generalised, and it matches LightGBM. Recorded as
  a deviation in the config and README.

### Scaling

- `minmax`: sklearn `MinMaxScaler` fit on the fold's training rows only; held-out values may fall outside
  [0, 1] and are not clipped (same rule as the Kaggle pipeline).
- `log`: `sign(x) * log1p(|x|)` per value (handles negative and zero values), computed in float64, then Min-Max
  fit on training rows as above.

### Budget rule

1. Before any full run, a short timing run on RunPod (a few thousand steps, one config) measures steps per
   second. Project total cost = steps for all 15 runs at 20 epochs (worst case) × measured time × pod price.
2. If the worst case fits under ~$8, train on all 8,036,891 rows.
3. If not, first use the cheapest suitable GPU. If it still doesn't fit, train on a fixed per-app subset:
   the largest cap K rows per app that fits the budget, drawn **once, before any fold split** from the
   2,000-row sample (proportionally by thread, seed 0, as `03_sample.py` did). The same subset is used by all
   three configs, so row and app-disjoint runs see the same rows per app; each fold then keeps only the
   subset rows that fall in its training and inner-validation sets. **The test rows stay the full LightGBM
   test fold** so metrics remain comparable. Max epochs, batch size and patience are not changed to save money.
4. If the cap needed is K < 500, stop and ask the user before running.
5. If a cap is used, LightGBM is also re-run (on the Mac, minutes) on the same capped training and
   inner-validation rows with the same folds, and the README reports both LightGBM numbers. This keeps the
   comparison like for like. K and the reason are recorded in the config and README.

### Failed or degenerate runs

- A non-finite loss stops that run; its `config.json` and `history.csv` are kept, and the run is marked
  `"status": "diverged"`. A run whose test predictions are all one class is kept and marked `"degenerate"`.
- These are reported as results (a finding about the paper's preprocessing on this data), not silently fixed.
  No automatic rerun: any rerun, with a documented change, needs the user's go-ahead and uses the rerun reserve.
- The other folds and configs keep running regardless.

## My calls (Claude's, not the user's — check these)

- **PyTorch, not TensorFlow.** Its replication matched TensorFlow on all ten Kaggle runs, it doesn't need
  TensorFlow on the pod, and data loading for 8M rows is simpler.
- **One seed per run (seed 0, matching LightGBM).** Fold-to-fold variation is the reported SD, as for LightGBM.
  Not five seeds per fold — it would multiply cost by 5.
- **Large batch size for evaluation only** (validation and test inference). Doesn't change results, saves time.
- **If the budget forces fewer rows:** cheaper GPU first, then a per-app cap drawn once before the fold split
  (shared by all configs), never fewer epochs; stop and ask below 500 rows per app; re-run LightGBM on the
  capped rows so the comparison stays like for like.
- **Diverged or all-one-class runs are reported as results**, not fixed automatically; reruns need the user's
  go-ahead.
- **Log variant only on the app-disjoint split** (agreed with the user: it is the split that matters for the
  comparison, and it saves 5 runs).

## Outputs

- Code: a training script in `android_baseline/scripts/` (next number in sequence, e.g. `09_transformer.py`)
  that imports `PaperTransformer` and reuses `04_train.py`'s sample loading, record metrics and app-level
  aggregation so the metrics are computed identically.
- Per run, under `android_baseline/out/transformer/<config>/fold<k>/`: `config.json` (all settings, deviations,
  versions, GPU, row counts, subset K if used), `history.csv`, `best.pt`, scaler parameters.
- Per config: `predictions_<config>.parquet` (`row_id, app_id, label, fold, proba, pred`) and `metrics.json`
  with the same keys as `out/default/metrics.json`, plus `app_level_<config>.csv`.
- A RunPod bundle builder alongside `scripts/build_torch_bundle.py` and a short run guide, like
  `docs/TORCH_RUNPOD_GUIDE.md`.
- Results table in `android_baseline/README.md`: LightGBM vs Transformer for each split/scaling, plus the
  row-vs-app gap. Small result files committed; predictions, checkpoints and caches git-ignored (as now).

## Tests (before any GPU spend)

- Fold reconstruction: every config's test, train and inner-validation rows equal LightGBM's (app lists for the
  group split; stored `fold` column and re-derived inner split for the row split). Group folds share no apps
  between any two roles.
- 92-feature selection matches `04_train.py` (names and order).
- Scaler is fit on training rows only; log transform handles negatives/zeros and is monotone.
- Model builds with 92 features and returns one logit per row.
- A tiny end-to-end run (a few apps, 1 epoch, CPU) writes every output file, and its metrics agree with
  recomputing them from its predictions file.

## Left to the builder

- How the data is packed for RunPod (e.g. one 92-column float32 array plus row metadata), compression, and
  whether it is uploaded with the bundle or separately.
- Data loader design (in-memory tensors and index arrays are fine; 8M × 92 float32 ≈ 3 GB).
- Whether runs execute sequentially in one process or as separate invocations, and resumability after a pod
  dies.
- Exact layout of the RunPod guide and bundle script, following the existing ones.

## Update 2026-11-28: run on the Mac with a per-app cap, and add a learning curve

Agreed with the user. These replace the RunPod parts of the design above where they conflict.

### Compute

- Measured on the Mac (PyTorch CPU, `PaperTransformer(92)`, batch 64): about 4,200 training rows/s in one process;
  Apple MPS is no faster. Four worker processes with 2 threads each give about 1,500 rows/s each (6,000 total).
  Inference is about 7,000 rows/s.
- All 8M rows would take days on the Mac, so the **budget rule's per-app cap is applied from the start, with no
  RunPod**: K = 200 rows per app (844,393 rows; apps with fewer rows keep all of theirs, minimum 196).
- The cap is drawn once, before any fold split, from the 2,000-row sample, proportionally by thread with seed 0,
  using `03_sample.py`'s allocation. Training and inner-validation rows are the capped rows that fall in each
  fold's train and inner-validation sets. **Test rows are the full LightGBM test fold** (all sampled rows of
  the test apps, or the stored row-split fold), so test sets are unchanged.
- LightGBM is re-run on the same capped training and inner-validation rows, with its stored settings. Both its
  capped and its stored full-sample results are reported.
- Estimated wall time: about 7 h, or 17 h if every run uses all 20 epochs. Runs are resumable: a run with a
  finished `metrics.json` is skipped.

### Learning curve (advisor's step 6)

- App-disjoint split only, `minmax` scaling (the paper's), all 5 folds.
- Training-app counts: 250, 500, 1,000, 2,000, and all (about 3,040). The "all" point is the `group_minmax` run
  itself. Subsets are stratified by label and nested (each smaller set is contained in the larger ones), drawn per
  fold with seed 0 from that fold's LightGBM training apps.
- The inner-validation apps and test apps stay fixed at the fold's full sets for every size, so only the amount of
  training data changes.
- Models: Transformer, LightGBM (stored settings) and Random Forest (100 trees, `max_features="sqrt"`,
  `class_weight="balanced"`). The balanced weights match the other two models and are a deviation from the
  paper's RF defaults. RF does not use the inner-validation set.
- Reported per size: record F1 and app majority-vote accuracy (mean ± SD over folds).

### Run list

| Group | Runs |
|---|---|
| Transformer `row_minmax`, `group_minmax`, `group_log` | 15 |
| Transformer learning curve (4 smaller sizes × 5 folds) | 20 |
| LightGBM on capped rows: row, group, and 4 learning-curve sizes | 30 |
| RF: group and 4 learning-curve sizes | 25 |

### Code

`android_baseline/scripts/12_transformer.py` (`09`–`11` are taken), with subcommands `subset`, `run`, `queue`,
`summarize`. Outputs go to `android_baseline/out/transformer/K200/<model>_<config>[_n<apps>]/fold<k>/`.
Tests live in `tests/android/` and run without the 3 GB cache, using a small synthetic sample, plus one test that
checks the fold reconstruction against the stored LightGBM folds when the cache exists.

**Update 2026-11-29: executed on RunPod, not the Mac.** The 90 runs ran on a RunPod RTX 3090 (4 Transformer processes sharing the GPU, tree models on the pod CPU; `android_baseline/RUNPOD.md`) to avoid hours of laptop load. Code, folds, cap and run list are unchanged. Results: `android_baseline/README.md`.
