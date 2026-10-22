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
