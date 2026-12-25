# Paper fact sheet

Every number you may need, where it comes from, and how far it can be pushed. Malware is the positive class.
"Programs correct" / "apps correct" = majority vote over all rows of a held-out program/app.
Sources: `RL` = `docs/RESEARCH_LOG.md`, `RR` = `docs/REPRODUCTION_RESULTS.md`, `AB` = `android_baseline/README.md`.
Last updated 2026-12-03. If a number here disagrees with a source, the source wins; tell Claude to fix this file.

**Wording guide (applies throughout):**
- Say "not better than", "level with", "consistent with", "suggests".
- Avoid "proves", "clearly worse", and "the model learns recording order" (it is inferred, not shown).
- Always state how many programs or apps a number rests on.

---

## 1. The anchor paper's claims

- Ananbeh & Alnozami 2026, JCVHT 22:45, doi 10.1007/s11416-026-00629-w (`papers/AnchorPaper.pdf`).
- Feature-token Transformer on the Kaggle "Malware Detection" dataset. 33 numeric features, each a token.
- Reported accuracy / precision / recall / F1:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Transformer | 0.999 | 1.00 | 0.99 | 0.990 |
| LSTM | 0.931 | 0.94 | 0.92 | 0.930 |
| 1D-CNN | 0.906 | 0.92 | 0.89 | 0.900 |
| RF | 0.838 | 0.85 | 0.82 | 0.790 |
| GB | 0.803 | 0.81 | 0.79 | 0.770 |
| SVM | 0.776 | 0.78 | 0.77 | 0.750 |

- The paper says cleaning removed 505 records. In our copy, cleaning removes nothing (no duplicates, missing or non-finite values).
- Protocol: random row split. The paper does not describe the 100-program × 1,000-time-step structure.

## 2. Datasets

### Kaggle (the paper's dataset)
- URL: https://www.kaggle.com/datasets/nsaravana/malware-detection, file `Malware dataset.csv`. The page description could not be read automatically; open it in a browser.
- Size: 100,000 rows, 35 columns: `hash`, `classification`, `millisecond` (0–999), and 32 numeric features.
- 100 programs × 1,000 rows. 50 malware (SHA-256 names), 50 benign (APK names). One label per program.
- Paper's 64/16/20 split = 64,000 / 16,000 / 20,000 rows.
- Architecture: 32-bit ARM. `lock` is constant at 0xBF000000 (the 32-bit ARM user-space limit), and `prio` holds user-space addresses 0xB6F02000–0xB6FFE000. Source: `runs/provenance`, RL 2026-12-02.

### Android PCB dataset
- Alawneh & Alkofahi, Mendeley Data, doi 10.17632/s87267tpp3.1. Check the exact title and year on Mendeley.
- 4,222 apps after exclusions: 2,614 malware, 1,608 benign (62% malware). Sampled rows: 8,036,891. Exclusions: `android_baseline/out/exclusions.csv`.
- Features: 101 non-constant, minus 9 clock-like = **92 default features**. Clock columns were identified by value, not name (`config/clock_features.json`).
- Dropping the clock columns cost about 1.6 F1 points (0.984 → 0.968, LightGBM app-disjoint). Source: AB.
- The device was reset before each app: recordings start 30–48 s after boot, with PIDs around 4.5k–5k. There is no cross-app clock.
- The release has no APK hashes, dates or family labels (`09_leakage_audit.py`).

### The two datasets are independent (`scripts/provenance_check.py`, `runs/provenance`, RL 2026-12-02)
- 4 of 50 named Kaggle benign apps are also in Android. For all 4, 0 of 131–335 distinctive Kaggle values (> 1e5) occur anywhere in the Android recording of the same app.
- Global search: 61.0% of Kaggle values in [1e5, 2^24) appear somewhere in Android, vs 60.5–60.7% for shifted control values. That is chance, so there are no shared rows.
- Architecture: Kaggle is 32-bit ARM. Android is arm64 (`mmap_base` 2^39), with 32-bit compatibility processes (2^32). 0xBF000000 never occurs in Android.
- Kernel era (header fields; names are unreliable, so treat this as supporting evidence):
  - Kaggle has `vm_truncate_count` and `fs_excl`, both removed in 2011 (commits 97a894136f29 and 4aede84b33d6, the latter in the 3.1 cycle).
  - Android has `vmacache_seqnum`, added in 2014 (commit 615d6e8756c8, the 3.15 cycle). Release tags are not yet verified.
- Same-named columns differ by orders of magnitude: `nvcsw` 347k vs 1.1k; `utime` 384k vs 46. Only process priority plausibly matches (Kaggle 112/114/120; Android `prio` median 116).
- **Can say:** Kaggle is not a relabelled subset of Android. Cross-dataset training/testing is infeasible because there is no feature mapping.
- **Cannot say:** whether they come from the same lab.

## 3. Methods facts

- **Transformer.**
  - Each feature is a token; width 32, 2 encoder blocks, 8 heads, 14,049 parameters on Kaggle.
  - Adam, learning rate 1e-3 (eps 1e-7), batch 64, ≤ 20 epochs, early stopping with patience 3 on validation loss (best checkpoint).
  - Implemented in TensorFlow/Keras and PyTorch; the two are indistinguishable on shared partitions (RR, "PyTorch replication").
- **Baselines** (`malware_detection/baselines/models.py`):
  - RF: 100 trees, sqrt features.
  - GB: 100 trees, depth 3, learning rate 0.1.
  - SVM: RBF, C = 1.
  - 1D-CNN and LSTM: paper architectures; each reads one row's features as a sequence.
  - 1-NN: Euclidean on Min-Max features. Learns nothing; a leakage probe, not a paper baseline.
- **LightGBM (Android):** ≤ 300 trees, 63 leaves, balanced class weights, early stopping.
- **Scaling:** Min-Max fitted on training rows only. On Android the Transformer also used signed log1p.
- **Kaggle protocols:**
  - Row split: 5 seeds (42–46).
  - Temporal split: per program, ms 0–639 train, 640–799 validate, 800–999 test; `millisecond` dropped.
  - Program-disjoint ("hash") split: 64/16/20 programs, 5 seeds, 20 test programs each.
  - Grouped CV: stratified 5-fold × 3 repeats = 15 folds; 16 of 80 training programs held out for validation.
- **Android protocols:**
  - LightGBM 5-fold StratifiedKFold (row) and StratifiedGroupKFold by app.
  - Transformer comparison: identical folds and inner validation split; training rows capped at 200 per app (844,393 rows); test = full fold (about 1.6M rows, about 845 apps per fold).
  - The Transformer uses class-weighted BCE, weight n / (2 n_c). This is a deviation from the paper, documented in `12_transformer.py`.
- **Intervals:** cluster bootstrap over programs/apps (rows of a program are not independent).

## 4. Section 5 – Leakage inflates the result

### Paper protocol, ours (row split, 5 seeds; RL 2026-11-22, `runs/baselines_row_*`, `runpod-results/runs/paper_row_five`)

| Model | Accuracy | Precision | Recall | F1 mean ± SD |
|---|---|---|---|---|
| Transformer | 0.9999 | 0.9999 | 0.9998 | 0.9999 ± 0.0001 |
| LSTM | 0.9976 | 0.9966 | 0.9987 | 0.9976 ± 0.0020 |
| 1D-CNN | 0.9998 | 0.9997 | 0.9999 | 0.9998 ± 0.0002 |
| RF | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| GB | 0.9994 | 0.9988 | 0.9999 | 0.9994 ± 0.0002 |
| SVM | 0.9846 | 0.9761 | 0.9935 | 0.9847 ± 0.0005 |
| 1-NN | 0.9998 | 0.9997 | 0.9999 | 0.9998 ± 0.0001 |

- **Can say:** the Transformer number reproduces; none of the paper's baseline numbers do. A model that learns nothing matches the Transformer.

### Why: test rows have near-copies in training (`scripts/nearest_neighbor_distance.py`, `runs/nn_distance`, RR)

| Measure | Row split | Temporal | Program-disjoint |
|---|---|---|---|
| Median distance to nearest training row | 0.0000 | 0.1059 | 0.2278–0.2925 |
| Test rows identical to a training row | 50.5–56.9% | 12.8% | 0% |
| Nearest training row from the same program | 99.88–99.94% | 80.2% | 0% |
| Nearest training row has the correct label | 99.96–100% | 98.1% | 69.1–86.1% |

### F1 by split (RR)

| Model | Row | Temporal | Program-disjoint (5 seeds) |
|---|---|---|---|
| Transformer | 0.99985 ± 0.00013 | 0.986 ± 0.008 | 0.876 ± 0.042 |
| RF | 1.0000 | 0.991 ± 0.002 | 0.887 ± 0.045 |
| 1-NN | 0.99978 | 0.981 (one run) | 0.773 ± 0.066 |

- Other models, program-disjoint (5 seeds): GB 0.881, SVM 0.873, CNN 0.857, LSTM 0.730 (seed SDs 0.04–0.12).
- **Temporal split:** less than 2 F1 points lost, vs 11–23 points when programs are unseen.
- **Leakage gap:** Transformer row → grouped CV is 0.9999 → 0.866, i.e. 12–13 F1 points.

### Grouped CV (15 folds, every program tested 3×; `scripts/grouped_cv.py`, `runs/grouped_cv`)

| Model | Accuracy | Precision | Recall | F1 | Programs correct (95% CI) | Folds beating Transformer |
|---|---|---|---|---|---|---|
| RF | 0.903 | 0.907 | 0.899 | 0.903 | 91% (82–95) | 11/15 |
| GB | 0.894 | 0.881 | 0.913 | 0.896 | 90% (83–95) | 12/15 |
| Transformer | 0.865 | 0.859 | 0.874 | 0.866 | 87% (78–91) | — |
| 1D-CNN | 0.860 | 0.842 | 0.888 | 0.864 | 88% (79–92) | 9/15 |
| SVM | 0.833 | 0.811 | 0.869 | 0.839 | 85% (79–92) | 4/15 |
| 1-NN | 0.767 | 0.757 | 0.789 | 0.772 | 80% (73–88) | — |
| LSTM | 0.741 | 0.778 | 0.676 | 0.723 | 75% (65–83) | 1/15 |

- Row F1 per fold ranges from 0.72 to 1.00 (shows how noisy single 20-program splits are).
- RF − Transformer mean paired F1: +0.034.
- **Can say:** the Transformer is not better than default tree ensembles.
- **Cannot say:** it is clearly worse (program-level intervals overlap).
- LSTM is the least stable (fold SD 0.11), possibly because of the paper's untuned setup.

## 5. Section 6 – What survives on Kaggle is largely a recording artifact

### Column audit (`scripts/column_audit.py`, `runs/column_audit`, RL 2026-11-12)
- 11 of 32 non-time columns are constant.
- `shared_vm` = `end_data` = `maj_flt` (byte-identical) hold 112/114/120, which look like priorities. 112 appears only in malware (10 programs).
- `static_prio` is a counter rising from 14k to 31k. It rises within 98 of 100 programs and only takes a few distinct values per program (median 3).
- `lock` = 0xBF000000, `task_size` = 0, `prio` holds ARM user addresses.
- No constant header shift explains the mismatches.

### Single column and counters (`scripts/shortcut_analysis.py`, `runs/shortcut`)
- A depth-3 tree on `static_prio` alone gets F1 0.884, 88% of programs, about as many as the full Transformer.
- RF importance ablation: all features 0.893 → without `static_prio` 0.861 → without the top 5, 0.745, then flat at about the 1-NN level.
- The first values of `static_prio`, `nvcsw`, `utime`, `vm_truncate_count`, `map_count` and `exec_vm` rise together across programs (Spearman 0.65–0.89 vs `static_prio`).

### Ablations on the 15 grouped-CV folds (RR)

| Features | Transformer F1 / programs | RF F1 / programs | 1-NN F1 / programs |
|---|---|---|---|
| All 32 | 0.866 / 87% | 0.903 / 91% | 0.772 / 80% |
| − `static_prio` − 11 constants (20) | 0.837 / 83% | 0.871 / 88% | 0.737 / 74% |
| − whole counter group (15) | 0.671 / 69% | 0.727 / 76% | 0.644 / 70% |

- Without the counter group, F1 fell in all 15 folds for every model. RF beats the Transformer in 12/15 folds (+0.062).

### Random-column control (`scripts/random_column_control.py`, `runs/random_column_control`, RL 2026-12-02; RF only)
- 19 informative units (21 columns; the 3 identical priority columns count as 1); 11 constants always dropped; 200 random 6-unit drops on the same 15 folds.
- Constants dropped only: F1 0.907, 91.3% of programs.
- Random drops: median F1 0.887 (5th–95th percentile 0.807–0.917, minimum 0.765); median 89.3% of programs (minimum 77.0%).
- Counter group: 0.727 / 76.0%, below all 200 draws on both metrics (empirical p < 1/201), and 4 F1 points below the worst draw.
- Dose-response:
  - Mean F1 by number of counters in the draw: 0 counters 0.897, 1: 0.887, 2: 0.885, 3: 0.864, 4: 0.831.
  - The 15 draws without any counter all stay at or above 0.881.
  - All 8 worst draws contain `static_prio`.
- Priority unit alone: 0.880 / 88.0% (mid-distribution, 78 of 200 draws at or below). Counters + priority: 0.724 / 74.7%.
- **Can say:** the counter group carries far more of the program-disjoint signal than a random set of six columns.
- **Cannot say:** why it does. Recording order is inferred.
- The Transformer was not run in the control, but in the plain ablation above it drops more than RF.

### Recording order / sessions (`scripts/session_check.py`, `runs/session_check`, RL 2026-12-02)
- No session, date or device column exists. Order is reconstructed by each program's first `static_prio`. The counters never reset (no reboot visible).
- First `static_prio` ranges from 13,988 to 30,039, below Linux's default `pid_max` of 32,768. It may be a PID (hypothesis only).
- Agreement with the `static_prio` order: `nvcsw` ρ 0.89; the other four counters 0.65–0.73.
- Label runs along the order: 18 by `static_prio`, 38 by the consensus of all six counters. Random orders give 51 on average; the minimum over 20,000 permutations was 33; P(≤ 38) = 0.006.
- Sequence (M = malware, b = benign):
  `MMMMMMMMMMMMMMMMbMMMMMMMMMMMMMbbMMbbMbbMbbMMMbMbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbMMMMMbMMMMMMMMbbbbbbbb`
- Gap batches: at every threshold (25–1,000 units) at least one batch mixes both classes. At 100–200 units, 48–58 programs sit in mixed batches, but the largest is 32 malware / 5–6 benign.
- Neighbourhood test (k = 10; mixed = under 80% same label; 41 mixed / 59 single-class programs):
  - All features: RF 94% vs 87%, Transformer 91% vs 82%.
  - Without counters: RF 76% vs 76%, Transformer 71% vs 66%.
  - Individually not significant (RF +6.8 points, CI −3.1 to +18.2).
- **Can say:** the label is not fully confounded with the reconstructed batch, but it is strongly clustered in recording order.
- **Cannot say:** "every session is one class", or "no model can separate the classes".

## 6. Section 7 – Android: no architecture advantage

### Leakage and earlier audits (AB)
- LightGBM, 92 features:
  - Row split: F1 0.99842, 100% of apps.
  - App-disjoint: F1 0.968 ± 0.003, acc 0.962, prec 0.972, rec 0.965; app vote acc 0.975, F1 0.980.
- Leakage gap: about 3 F1 points (Kaggle: 12–13).
- Package-prefix-disjoint split (likely repackaged variants kept together): F1 changes by less than 0.001 (`10_prefix_split.py`). Apps with a same-prefix sibling in training are not classified better.
- 1-NN diagnostics (60 rows per app):
  - Row split: 99.9% of apps. App-disjoint: 92.2% (LightGBM: 97.5%). On Kaggle the 1-NN gap was 80% vs 91%.
  - Exact copies: about 0% (Kaggle 50–57%).
- Best single feature (`mm_struct_hiwater_rss`, depth-3 tree): 88.5% of unseen apps.

### Collection-artifact audit (`scripts/14_artifact_audit.py`, `out/artifact_audit`, AB, RL 2026-12-02)
- Columns: 20 of 92 are near-constant (one value in at least 99% of rows); 5 byte-identical groups; 7 only rise within a thread.
- Names do not match values: `map_count` and `last_switch_count` hold addresses about 4.9e11; `task_size` holds small integers.
- No drift with apk-list order (|ρ| ≤ 0.07).
- Boot timing:
  - Malware median start 37.0 s vs benign 33.1 s; class AUC 0.82.
  - No kept feature tracks it within a class (|ρ| ≤ 0.27).
  - Timing-balanced app accuracy: LightGBM 0.965 vs 0.975 overall; Transformer 0.962 vs 0.968.
  - Malware accuracy by start-time tercile: 0.98 / 0.98 / 0.96.
- **Process layout (32-bit vs 64-bit):**
  - 63% of malware apps (1,639 of 2,614) run entirely as 32-bit processes, vs 13% of benign apps (203 of 1,608). Class AUC of the 32-bit share: 0.72.

| App accuracy | 32-bit benign (203) | 64-bit malware (897) | 32-bit malware (1,639) | 64-bit benign (1,370) | Mean of 4 | Overall |
|---|---|---|---|---|---|---|
| LightGBM (full) | 0.892 | 0.933 | 0.996 | 0.990 | 0.953 | 0.975 |
| LightGBM (K200) | 0.887 | 0.932 | 0.991 | 0.988 | 0.950 | 0.972 |
| RF (K200) | 0.877 | 0.924 | 0.992 | 0.986 | 0.945 | 0.970 |
| Transformer, log (K200) | 0.872 | 0.938 | 0.990 | 0.979 | 0.944 | 0.968 |

- **Can say:** about 2–2.5 points are consistent with a layout (likely app-age) shortcut.
- **Cannot say:** that the models use it. This is an association; retraining would test it, and it was not run.
- Classes cannot be ordered in time on Android (device reset per app), so the Kaggle batch analysis cannot be repeated.

### Transformer vs trees (`scripts/12_transformer.py`, `13_compare.py`, `out/transformer/K200`, AB, RL 2026-11-29)
- 90 runs on a RunPod RTX 3090. App-disjoint, 4,222 apps, each tested once:

| Model | Row F1 mean ± SD | App F1 | App accuracy |
|---|---|---|---|
| LightGBM | 0.966 ± 0.005 | 0.978 | 97.2% |
| RF | 0.964 ± 0.005 | 0.975 | 97.0% |
| Transformer, signed log | 0.956 ± 0.002 | 0.974 | 96.8% |
| Transformer, Min-Max (paper) | 0.953 ± 0.005 | 0.972 | 96.6% |

- Row split, capped: LightGBM row F1 0.9977 (app 100%); Transformer 0.9765 (app 99.4%). Leakage gap: 3.1 vs 2.3 points.
- LightGBM beats the Transformer on row F1 in 5/5 folds (by 0.5–1.6 points).
- App level, paired bootstrap over apps (95% CI; covers app sampling, not training seed):
  - LightGBM − Transformer (log): +0.45 points (CI −0.02 to +0.92); 63 vs 44 apps that only one of them gets right.
  - LightGBM − Transformer (Min-Max): +0.66 (CI +0.24 to +1.11).
  - RF − Transformer (log): +0.19 (CI −0.28 to +0.66).
  - LightGBM − RF: +0.26 (CI −0.09 to +0.66).
  - Log − Min-Max: +0.21 (CI −0.31 to +0.73).
- Capped LightGBM 0.966 vs uncapped 0.968: the cap costs little.
- Transformer epochs:
  - App-disjoint: best epoch 1–8, stops by epoch 5–11.
  - Row split: best epoch 13–20, still improving at 20, so 0.977 is not its ceiling.
- **Can say:** the Transformer gives no advantage over default tree ensembles; per app the gap is under 1 point.

### Learning curve (one seed per point; row F1 / app accuracy)

| Training apps | 250 | 500 | 1,000 | 2,000 | all (about 3,000) |
|---|---|---|---|---|---|
| LightGBM | 0.932 / 93.3% | 0.950 / 95.5% | 0.955 / 96.1% | 0.964 / 96.9% | 0.966 / 97.2% |
| RF | 0.929 / 92.5% | 0.943 / 94.7% | 0.953 / 95.7% | 0.960 / 96.5% | 0.964 / 97.0% |
| Transformer (Min-Max) | 0.928 / 94.2% | 0.936 / 94.9% | 0.946 / 96.1% | 0.952 / 96.5% | 0.953 / 96.6% |

- At 250 apps: Transformer − LightGBM +0.95 points app accuracy (CI +0.24 to +1.63); − RF +1.68 (CI +0.97 to +2.42). One seed and one subset per fold.
- **Cannot claim** a small-data advantage until it is repeated with at least 5 seeds (advisor item 4).

### Early detection (`scripts/15_early_detection.py`, `out/early_detection`, AB, RL 2026-12-24)
- Saved app-disjoint predictions (4,222 apps, one training seed), majority vote (ties = malware). No retraining.
- One snapshot (sweep) covers all of an app's threads and takes about one second; median 23 per app.
- App accuracy (%):

| First snapshots (sweeps) | 1 | 2 | 3 | 5 | 10 | 20 | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 94.6 | 96.6 | 96.9 | 97.3 | 97.3 | 97.2 | 97.2 |
| RF | 94.9 | 96.8 | 96.7 | 97.0 | 97.0 | 97.0 | 97.0 |
| Transformer, log | 91.8 | 95.4 | 96.4 | 96.8 | 96.9 | 96.8 | 96.8 |
| Transformer, Min-Max (paper) | 90.2 | 94.7 | 95.9 | 96.3 | 96.6 | 96.7 | 96.6 |

| Needed to get and stay within 1 point of final (95% CI) | Snapshots | First k rows | Random k rows |
|---|---|---|---|
| LightGBM | 2 (2–3) | 200 (200–500) | 2 (2–3) |
| RF | 2 (2–2) | 200 (100–200) | 3 (2–3) |
| Transformer, log | 3 (2–3) | 500 (500–500) | 3 (3–3) |
| Transformer, Min-Max | 3 (3–5) | 500 (500–1,000) | 3 (3–3) |

- LightGBM − Transformer (log), paired: +2.8 points after 1 snapshot (CI +2.2 to +3.5), +1.3 after 2 (+0.8 to +1.8), +0.4 after 10 (−0.1 to +0.8).
- After 1 snapshot, benign accuracy: LightGBM 92.5%, RF 91.0%, Transformer 86.6% (log) / 82.3% (Min-Max). Malware accuracy: 95.0–97.2% for all four.
- Rows: the first 10 rows give 64–74%, 10 random rows from the whole recording 96.6–97.2%. The first rows reflect thread listing order, not time.
- **Can say:** all models reach within 1 point of their final accuracy after 2–3 snapshots (a few seconds); the Transformer shows no early-detection advantage, and is less accurate than LightGBM and RF after 1–2 snapshots.
- **Cannot say:** that malware is detected within seconds of launch (recording start is not known to be app start), or how models trained for early detection would do (these were trained on whole recordings).

## 7. Pending (advisor's list) — do not write results for these yet
- Item 3: family-disjoint (AVClass) and temporal splits. The release lacks hashes, dates and families; feasibility check pending.
- Item 4: learning curve with at least 5 seeds.
- Item 5: windowed Transformer vs trees on window statistics.
- Item 7: cross-dataset. Infeasible; see section 2.
- Optional (not on the advisor's list): layout retraining test; tuned comparison with equal budgets.

## 8. Citations in `references.bib` (check every `VERIFY` note)
- `arp2022dos` (USENIX Security 2022): pitfalls including data snooping and spurious correlations.
- `pendlebury2019tesseract` (USENIX Security 2019): spatial and temporal bias in Android malware detection.
- `kapoor2023leakage` (Patterns 2023): leakage across ML-based science.
- `grinsztajn2022tree` (NeurIPS 2022 D&B): trees vs deep models on tabular data.
- `gorishniy2021revisiting` (NeurIPS 2021): FT-Transformer, feature tokens.
- `vaswani2017attention`, `breiman2001random`, `ke2017lightgbm`: the models.
- `allix2016androzoo`, `sebastian2016avclass`: for the family-split limitation.
- Still needed: 2–4 process/PCB-based detection papers, including the Android dataset authors' own paper.
