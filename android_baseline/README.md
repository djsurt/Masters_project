# Android PCB grouped-split baseline

Scripts (run from the repo root with `.venv/bin/python -I`): `01_convert.py test|full` -> `02_build_tables.py` -> `03_sample.py` -> `04_train.py`.
Outputs are in `out/` (`parquet/` and `cache/` are git-ignored, ~2.3 GB and ~3.0 GB).

## Decisions applied
- Metadata, not features: `task_struct_pid` (-> `pid`) and position 26 (-> `tgid`; header says `task_struct_policy`). Position 28 keeps its name `task_struct_tgid` and stays a feature. Both flagged "header uncertain" (`out/features.json`, Parquet schema metadata).
- `PCB_count` excluded: it counts 0,1,2,... within each snapshot sweep and resets to 0 (99.8% of steps are +1, the rest are resets). The implied sweep number is stored as extra metadata column `sweep`.
- Dropped: 17 constant columns (re-verified across all files), 11 empty files, 6 malformed rows (all benign), both files named `com.ihandysoft.ledflashlight.mini`. All logged in `out/exclusions.csv`.
- Group key = first 16 hex chars of the file SHA-256 (`out/apps.csv`).
- Parquet: float32 features, zstd level 3, `app_id`, `label`, `pid`, `tgid`, `row_idx` (0-based data-line index in the original CSV), `sweep`. 2.49 GB total (test-batch projection was 2.55 GB).
- Sample: up to 2,000 rows/app, proportional by thread (min 1 per thread), seed 0 -> `out/sample_row_ids.parquet` (8,036,891 rows).
- LightGBM: 300 trees max, lr 0.1, 63 leaves, balanced class weights, early stopping 25 on an inner validation set. Group split: app-disjoint inner validation (10% of training group keys). Row split: random stratified 10% of training rows.

## Apps after exclusions
| | files (apps) | distinct group keys | rows kept |
|---|---:|---:|---:|
| benign | 1,608 | 1,606 | 30,435,353 |
| malware | 2,614 | 2,614 | 54,075,663 |

## Results (malware = positive; mean +/- SD over 5 folds)
| Split | Record F1 | Record balanced acc. | App majority-vote acc. | Mean per-app correct fraction |
|---|---:|---:|---:|---:|
| Random-row | 0.99978 +/- 0.00001 | 0.99971 +/- 0.00001 | 1.0000 | 0.9996 |
| StratifiedGroupKFold by group key | 0.9842 +/- 0.0028 | 0.9806 +/- 0.0036 | 0.9870 (benign 0.9863, malware 0.9874) | 0.9806 |

Group folds are app-disjoint (0 apps shared between train and test; 844-845 test apps each). Row-split app-level numbers pool every app's out-of-fold rows.

## Caution
The grouped score is much higher than on the earlier 100-hash dataset (0.876). The top features (~45% of gain) are `task_struct_cpuset_slab_spread_rotor` (values ~1e10-1e13, look like a boot-relative timestamp rather than a rotor; header uncertain) and `mm_struct_hiwater_rss` (app-level AUC 0.08, i.e. strongly separated by class). That pattern fits a collection-session or device difference between the benign and malware batches. There is no session or family metadata to test it, and repackaged malware variants may also leak across folds.

## Feature ablation (grouped split, same folds; `scripts/05_clock_profile.py`, `06_ablation.py`, `config/clock_features.json`)
| Variant | Features | Record F1 | Balanced acc. | App vote acc. | Top features (mean gain share) |
|---|---:|---:|---:|---:|---|
| all features (baseline) | 101 | 0.9842 +/- 0.0028 | 0.9806 | 0.9870 | cpuset_slab_spread_rotor, hiwater_rss |
| 1: no cpuset_slab_spread_rotor, no hiwater_rss | 99 | 0.9839 +/- 0.0032 | 0.9804 | 0.9867 | cpuset_mem_spread_rotor 0.38, highest_vm_end 0.20, oublock 0.06 |
| 2: no clock-like (9 cols) | 92 | 0.9681 +/- 0.0032 | 0.9612 | 0.9749 | hiwater_rss 0.33, oublock 0.16, gtime 0.08 |
| 3: no clock-like, no hiwater_rss | 91 | 0.9668 +/- 0.0033 | 0.9595 | 0.9721 | highest_vm_end 0.31, oublock 0.15, locked_vm 0.09 |

## Feature subsets (grouped split, same folds; `scripts/07_subsets.py`, clock-like columns excluded)
| Subset | Features | Record F1 | Balanced acc. | App vote acc. (benign / malware) | Top features |
|---|---:|---:|---:|---:|---|
| (a) address-like `mm_struct_*` (p99 >= 1e11) | 14 | 0.773 +/- 0.013 | 0.764 | 0.725 (0.825 / 0.663) | mmap_base 0.47, map_count 0.18 |
| (b) behavioural counters (CPU time, faults, context switches, block I/O) | 25 | 0.945 +/- 0.003 | 0.933 | 0.953 (0.952 / 0.954) | oublock 0.39, gtime 0.18, cgtime 0.09 |

Address-like columns alone are well above chance (0.50 balanced acc.) but far below the behavioural counters, so layout/address values carry some class signal that behaviour alone does not need. `task_struct_last_switch_count` sits in the same ~5e11 value cluster but is not an `mm_struct_` column, so it is not in (a).

## Misclassified apps, variant 2 (`scripts/08_misclassified.py`, list in `out/ablation/misclassified_v2.csv`)
106 of 4,222 apps have a wrong majority vote (67 malware of 2,614, 39 benign of 1,608); 47 are wrong on >90% of their rows, 18 are close calls (>= 40% correct). 35 were already wrong in the baseline; 71 became wrong when the clock columns were removed.
- Malware: 76% of misclassified malware apps are single-process, versus 33% of all malware (error rate 5.9% single-process vs 0.9% multi-process). Benign apps are mostly single-process (83%), so single-process malware looks like typical benign apps.
- Benign: errors concentrate in small recordings (6.2% error under 6,000 rows vs 2.1% above) and low thread counts (7.8% in the lowest thread quartile vs <= 1% elsewhere).
- Misclassified apps have fewer rows than average (benign median 11.2k vs 16.4k; malware 10.7k vs 13.8k). Thread count alone is not a clean predictor.
- Errors are spread across folds (18, 18, 17, 27, 26).

## Default feature set: variant 2 (no clock-like columns)
From now on `04_train.py` uses the 92 features left after dropping the 9 clock-like columns (`config/clock_features.json`); `--all-features` restores the 101-feature baseline. Default runs write to `out/default/`.
Why: the clock-like columns (boot-relative timestamps and elapsed-time accumulators such as `cpuset_*_spread_rotor`, `sched_info_last_arrival`, `start_time`) are properties of when a recording was made, not of how an app behaves. They can encode collection order or device uptime and would not exist for a new app observed at a different time. Removing them costs about 1.6 F1 points (0.984 -> 0.968) and the model still relies on behavioural and memory columns, so the lower number is the more defensible estimate. The row-split baseline with the default features has not been re-run; its stored results are for all 101 features.

## Default-feature results (92 features, `04_train.py`, `out/default/`)
| Split | Record F1 | Record balanced acc. | App vote acc. | Mean per-app correct fraction |
|---|---:|---:|---:|---:|
| Random-row | 0.99842 +/- 0.00007 | 0.99793 +/- 0.00009 | 1.0000 | 0.9976 |
| StratifiedGroupKFold by group key | 0.96813 +/- 0.00323 | 0.96120 +/- 0.00337 | 0.9749 (benign 0.976, malware 0.974) | 0.9608 |

The grouped numbers match the variant-2 ablation exactly, so the default pipeline reproduces it. The row-vs-group F1 gap is 3.0 points (baseline with 101 features: 1.6).

## What is (not) in git
Committed: scripts, config, this README, and small result files (metrics, importances, fold app lists, `apps.csv`, `exclusions.csv`, `clock_profile.csv`, `ablation/misclassified_v2.csv`, `sample_row_ids.csv.gz`: one line per app, `app_id,row_idx_list` with space-separated 0-based CSV data-line indices; the row ID is `app_id:row_idx`).
Not committed (regenerate or fetch separately): `out/parquet/` (run `01_convert.py full`), `out/cache/`, `out/manifest/` (written by `01_convert.py`), all `out/**/*.parquet` (sample row IDs as Parquet from `03_sample.py`, and predictions from `04_train.py`/`06_ablation.py`/`07_subsets.py`), and `out/*.log`. The raw zips in `android_documented_dataset/` are git-ignored at the repo root.

## Leakage audit (`scripts/09_leakage_audit.py` -> `out/leakage_audit/`, no training)
- **Identifiers.** `app_id` is the package name. `group_key` hashes the recording CSV, not the APK. There are no APK hashes, family labels or dates in the release.
- **Package-prefix groups.** 193 prefixes (first two components) have 2+ apps, covering 632 apps.
  - Malware-only families such as `com.android.app2533xx` (37), `com.iapp` (24), `xsld.mbb` (21) and `twz.yygame` (19) span all folds.
  - Apps with a same-prefix sibling in training are not classified better: malware vote accuracy 0.965 vs 0.975, benign 0.980 vs 0.975.
- **Recording clock.** Recordings start 30–48 s after boot (PIDs ~4.5k–5k), so the device was reset per app and there is no cross-app clock.
  - Malware starts about 4 s later than benign (medians 37 vs 33 s; AUC 0.82). The clock columns are excluded from the default features.

## Prefix-disjoint split (`scripts/10_prefix_split.py` -> `out/prefix_split/`)
This uses the same 92 features, LightGBM settings and fold procedure as the default grouped split. Apps sharing a two-part package prefix (632 apps in 193 prefixes; label ignored) are always kept on the same side, for both the test and the early-stopping validation split. That gives 3,782 grouping units.

| Split | Record F1 | Balanced acc. | App vote acc. (benign / malware) |
|---|---:|---:|---:|
| App-disjoint (default) | 0.9681 +/- 0.0032 | 0.9612 | 0.9749 (0.976 / 0.974) |
| Prefix-disjoint | 0.9672 +/- 0.0038 | 0.9603 | 0.9728 (0.973 / 0.973) |

- The difference is within fold-to-fold variation. The fold assignments also differ, so differences of ~0.001 are noise.
- Apps in shared-prefix groups lose under a point: benign 0.977 -> 0.969, malware 0.965 -> 0.961. `com.android.app*` drops most, 0.92 -> 0.86.
- `xsld.mbb`, `twz.yygame`, `psg.nll` and `com.qq` stay at 100% with no sibling in training.
- Conclusion: same-prefix variants do not inflate the app-disjoint score. This covers only families with recognisable package names; most malware has random names.

## Kaggle-style diagnostics (`scripts/11_diagnostics.py` -> `out/diagnostics/`)
- **Setup.**
  - Data: 60 rows per app (253,320 rows, 4,222 apps) and the default 92 features, Min-Max scaled on each training fold, Euclidean distance.
  - Row split: each app's rows are spread over 5 folds.
  - App split: the default app-disjoint folds.
  - Both splits train on about 203k rows.

| | Row split | App-disjoint split |
|---|---:|---:|
| 1-NN row F1 / balanced acc. | 0.931 / 0.906 | 0.876 / 0.838 |
| 1-NN app vote acc. (benign / malware) | 0.999 (0.998 / 0.999) | 0.922 (0.914 / 0.928) |
| Median distance to nearest training row | 0.059 | 0.108 |
| Test rows with an exact copy in training | 0.0008% | 0% |
| Test rows within 0.01 of a training row | 17.6% | 0.4% |
| Nearest training row from the same app | 47.6% | 0% |
| LightGBM (full sample) record F1 / app vote, for reference | 0.998 / 1.000 | 0.968 / 0.975 |

- **Row split.** A lookup classifies 99.9% of apps correctly. Only about half of test rows find their nearest neighbour in the same app, and almost none are exact copies, because rows within an app vary across threads and processes.
- **App split.** 1-NN still gets 92% of unseen apps right, 5 points below LightGBM. On Kaggle the gap was 11 points (80% vs 91%).
- **Single features** (depth-3 tree, app split; full table `out/diagnostics/single_feature.csv`):
  - The best single features are memory-layout and size columns: `mm_struct_hiwater_rss` 88.5% of apps (app-median AUC 0.92), `highest_vm_end` 88.0%, `locked_vm` 86.8%, `task_size` 82.0%.
  - These values are not what the names say. For example, `mm_struct_task_size` holds small integers such as 0x57f, so the Android header is unreliable too.
  - Behavioural counters alone (oublock, min_flt, utime, nvcsw) reach 73–76%, with high benign accuracy and low malware accuracy.
  - As on Kaggle, a single column gets close to the full model (88.5% vs 97.5%), but here it is a memory column, not a recording-order clock.

## Transformer vs trees on the same folds (`scripts/12_transformer.py` -> `out/transformer/K200/`, 2026-11-29)
- **Setup.**
  - The paper's Transformer (92 feature tokens, width 32, 2 blocks, 8 heads; Adam 1e-3, batch 64, ≤ 20 epochs, patience 3, class-weighted BCE), LightGBM (`04_train.py` settings) and RF (100 trees, balanced class weights).
  - All three use LightGBM's exact folds and inner validation split.
  - Training and validation rows are capped at 200 per app (844,393 rows); test rows are the full fold (about 1.6M rows, about 845 apps).
  - Learning curve: nested, label-stratified subsets of 250 / 500 / 1,000 / 2,000 / all (about 3,000) training apps.
  - 90 runs on a RunPod RTX 3090. Design: `docs/superpowers/specs/2026-10-24-android-transformer-design.md`.
- **Results** (mean over 5 folds; app = majority vote; 4,222 apps, each tested once):

| Model | Row split: row F1 / app acc. | App-disjoint: row F1 | App F1 | App acc. |
|---|---:|---:|---:|---:|
| LightGBM | 0.998 / 1.000 | 0.966 ± 0.005 | 0.978 | 0.972 |
| RF | — | 0.964 ± 0.005 | 0.975 | 0.970 |
| Transformer, signed-log scaling | — | 0.956 ± 0.002 | 0.974 | 0.968 |
| Transformer, Min-Max (paper) | 0.977 / 0.994 | 0.953 ± 0.005 | 0.972 | 0.966 |

| Training apps | 250 | 500 | 1,000 | 2,000 | all |
|---|---:|---:|---:|---:|---:|
| LightGBM row F1 / app acc. | 0.932 / 0.933 | 0.950 / 0.955 | 0.955 / 0.961 | 0.964 / 0.969 | 0.966 / 0.972 |
| RF | 0.929 / 0.925 | 0.943 / 0.947 | 0.953 / 0.957 | 0.960 / 0.965 | 0.964 / 0.970 |
| Transformer (Min-Max) | 0.928 / 0.942 | 0.936 / 0.949 | 0.946 / 0.961 | 0.952 / 0.965 | 0.953 / 0.966 |

- **Paired comparisons** (`scripts/13_compare.py`; app-level 95% intervals from a paired bootstrap over apps, which covers app sampling only, not training seed):
  - LightGBM beats the Transformer on row F1 in 5 of 5 folds (by 0.5–1.6 points). At the app level the gap shrinks: +0.45 points app accuracy over the log Transformer (CI −0.02 to +0.92; 63 vs 44 apps that only one model gets right) and +0.66 over the Min-Max one (CI +0.24 to +1.11).
  - RF vs the log Transformer: +0.19 points (CI −0.28 to +0.66), no detectable difference. LightGBM vs RF: +0.26 (CI −0.09 to +0.66).
  - Log vs Min-Max scaling: +0.21 points (CI −0.31 to +0.73), no detectable difference.
  - Learning curve: with 250 training apps the Transformer has the best app accuracy (+0.95 points over LightGBM, CI +0.24 to +1.63; +1.68 over RF), although its row F1 is not higher. From 500 apps on, it is level with or below LightGBM.
- **Reading.**
  - The capped LightGBM (0.966) is within 0.2 points of the uncapped default run (0.968), so the cap costs little.
  - The Transformer's row predictions are worse than the trees', but majority voting over an app's rows recovers most of the gap.
  - Under the app-disjoint split the Transformer's validation loss stops improving after 1–8 epochs. Under the row split it keeps improving to epoch 13–20, because the validation rows come from training apps.
  - The row split inflates the Transformer less than LightGBM (row F1 gap 2.3 vs 3.1 points), but its row-split runs were still improving at epoch 20, so 0.977 is not its ceiling.
- **Caveats.** One training seed per run. The 250-app advantage is a single seed on one subset per fold. Hyperparameters are the paper's defaults for every model.

## Collection-artifact audit (`scripts/14_artifact_audit.py` -> `out/artifact_audit/`, no training, 2026-12-02)
- **Columns (92 default features).**
  - 20 are near-constant (one value in at least 99% of rows).
  - 5 groups of byte-identical columns, for example `task_struct_utime` = `task_struct_utimescaled` and `task_struct_trace_recursion` = `task_struct_stime`.
  - 7 only rise within a thread (cumulative counters).
  - Names often do not fit the values. `mm_struct_map_count` and `task_struct_last_switch_count` hold user-space addresses (about 4.9e11), `mm_struct_task_size` holds small integers, and `task_struct_btrace_seq` holds 0/8, mirroring the process layout below. Describe features by value, not name.
- **List order.** No feature drifts with an app's position in its class's apk list (|Spearman| ≤ 0.07 within each class).
- **Boot timing** (`first_uptime_s`; malware median 37.0 s, benign 33.1 s; AUC 0.82):
  - No kept feature tracks it within a class (|ρ| ≤ 0.27).
  - Within 1-second start-time bins that contain both classes, accuracy holds. Timing-balanced app accuracy is 0.965 (LightGBM full) vs 0.975 overall; Transformer (log) 0.962 vs 0.968.
  - Malware that starts as early as typical benign apps is not missed more often (malware accuracy by start-time tercile 0.98 / 0.98 / 0.96).
  - The timing difference does not appear to drive the score.
- **Process layout (32-bit vs 64-bit).**
  - `mm_struct_mmap_base` is 2^32 (32-bit process layout) or 2^39 (64-bit). The address columns (`start_code`, `mmap_base` and others) carry the same split.
  - 63% of malware apps run entirely as 32-bit processes (1,639 of 2,614), vs 13% of benign apps (203 of 1,608). The 32-bit row share alone has class AUC 0.72.
  - This is a property of how an app was built (likely its age), not of its behaviour.
  - Every model does worst where layout points the wrong way:

| App vote accuracy | 32-bit benign (203) | 64-bit malware (897) | 32-bit malware (1,639) | 64-bit benign (1,370) | Mean of 4 cells | Overall |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM (full) | 0.892 | 0.933 | 0.996 | 0.990 | 0.953 | 0.975 |
| LightGBM (K200) | 0.887 | 0.932 | 0.991 | 0.988 | 0.950 | 0.972 |
| RF (K200) | 0.877 | 0.924 | 0.992 | 0.986 | 0.945 | 0.970 |
| Transformer, log (K200) | 0.872 | 0.938 | 0.990 | 0.979 | 0.944 | 0.968 |

- **Reading.**
  - About 2–2.5 points of the app-level score are consistent with a layout shortcut. Balancing the four cells gives about 94.5–95.3% instead of 96.8–97.5%.
  - Most of the score survives, and the model ranking is unchanged.
  - The minority cells may also be harder for other reasons, so this is an association, not a measured causal effect. Retraining without the layout-revealing columns, or within one layout, would test it.

## Early detection (`scripts/15_early_detection.py` -> `out/early_detection/`, no training, 2026-12-24)
- **Setup.** The saved app-disjoint K200 predictions, re-scored using only part of each app. Majority vote, ties count as malware. Apps with less data than asked for use all they have (522 apps have under 20 sweeps). "Rows" are the sampled rows (up to 2,000 per app). Random k is the mean of 20 draws.
- One sweep is one snapshot of all the app's threads, about one per second. The median app has 23.

App vote accuracy (%), 4,222 apps:

| First snapshots (sweeps) | 1 | 2 | 3 | 5 | 10 | 20 | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 94.6 | 96.6 | 96.9 | 97.3 | 97.3 | 97.2 | 97.2 |
| RF | 94.9 | 96.8 | 96.7 | 97.0 | 97.0 | 97.0 | 97.0 |
| Transformer, log | 91.8 | 95.4 | 96.4 | 96.8 | 96.9 | 96.8 | 96.8 |
| Transformer, Min-Max (paper) | 90.2 | 94.7 | 95.9 | 96.3 | 96.6 | 96.7 | 96.6 |

| Rows per app | 1 | 5 | 10 | 50 | 100 | 200 | 500 | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM, first k / random k | 75.3 / 95.9 | 75.2 / 97.0 | 72.5 / 97.2 | 90.9 / 97.2 | 95.4 / 97.2 | 96.8 / 97.2 | 97.3 / 97.2 | 97.2 |
| RF | 74.3 / 95.7 | 76.5 / 96.7 | 74.3 / 96.9 | 92.5 / 96.9 | 95.8 / 96.9 | 96.9 / 96.9 | 96.9 / 96.9 | 97.0 |
| Transformer, log | 73.0 / 94.4 | 72.5 / 96.4 | 68.4 / 96.7 | 85.1 / 96.8 | 92.3 / 96.8 | 95.0 / 96.8 | 96.6 / 96.8 | 96.8 |
| Transformer, Min-Max | 65.0 / 94.3 | 65.3 / 96.3 | 64.4 / 96.6 | 77.8 / 96.6 | 88.0 / 96.6 | 93.1 / 96.6 | 96.0 / 96.6 | 96.6 |

| Needed to get and stay within 1 point of final (95% CI) | Snapshots | First k rows | Random k rows |
|---|---|---|---|
| LightGBM | 2 (2–3) | 200 (200–500) | 2 (2–3) |
| RF | 2 (2–2) | 200 (100–200) | 3 (2–3) |
| Transformer, log | 3 (2–3) | 500 (500–500) | 3 (3–3) |
| Transformer, Min-Max | 3 (3–5) | 500 (500–1,000) | 3 (3–3) |

- **Paired gaps** (app bootstrap, 95% CI): LightGBM − Transformer (log) is +2.79 points (+2.16 to +3.48) after 1 sweep, +1.28 (+0.76 to +1.82) after 2, +0.52 (+0.09 to +0.95) after 5 and +0.36 (−0.09 to +0.78) after 10.
- **Early errors are mostly benign apps called malware.** After 1 sweep, benign / malware accuracy is 92.5 / 95.9 (LightGBM), 91.0 / 97.2 (RF), 86.6 / 95.0 (log) and 82.3 / 95.1 (Min-Max).
- **First k rows is not a time axis.** All of an app's threads are listed in each sweep, so the first 10 rows are the first few threads. Ten random rows from inside sweep 1 give 88.8–94.1% vs 64.4–74.3% for the first ten (one-off check, one draw).
- **Sensitivity.** Restricting to the 3,700 apps with at least 20 sweeps changes sweep accuracies by at most about 0.3 points.
- **Caveats.** Models were trained on rows from whole recordings. One training seed. Recordings start 30–48 s after boot, so sweep 1 is the start of the recording, not necessarily of the app. At k = 2 rows, ties favour malware (`ties` in `curve.csv`).
