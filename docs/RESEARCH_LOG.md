# Research log

Running record of what has been done, what was found, and what is open. Newest entries at the bottom of
each section. Detailed tables and methods live in [REPRODUCTION_RESULTS.md](REPRODUCTION_RESULTS.md);
this file is the short version for picking the project back up. Agents: read this first and append to it.

## Research question

From the advisor (Prof. Fabio Di Troia, 2026-10-27): *"How much of the reported performance survives
leakage-free evaluation, and does the architecture matter once it does?"* His suggested experiments were
(1) a trivial baseline (kNN or RF) under the random split, (2) nearest-neighbour distance from test rows to
the training set under both splits, (3) a within-ID temporal split. All three are done (2026-11-03).

## Timeline

**Before 2026-11-03.** Reproduced the paper's Transformer in TensorFlow and PyTorch. Row split
F1 0.99985; hash (program-disjoint) split F1 0.876 ± 0.042 (5 seeds, 20 test programs each). Started a
separate Android PCB dataset track (`android_baseline/`, LightGBM, 4,222 apps); there, clock-like columns
turned out to encode collection time and were dropped from the default feature set.

**2026-11-03: advisor's three experiments** (branch `leakage-analysis`, commit `8e6b4b9`).
- Added `knn` (1-NN lookup) baseline and `--split temporal` (per program: ms 0–639 train, 640–799 val,
  800–999 test; `millisecond` dropped as a feature).
- F1 (row / temporal / hash): Transformer 0.9999 / 0.986 / 0.876; RF 1.000 / 0.991 / 0.887;
  1-NN 0.9998 / 0.981 / 0.773.
- Row split: 99.9% of test rows have a same-program nearest training row; 50–57% have an exact copy.
- Conclusions: the row-split score is explained by program overlap (a lookup matches it); temporal split
  sits near the row-split end; the paper's RF = 0.79 is not reproduced (local RF = 1.0 on row split);
  RF ≥ Transformer on unseen programs.

**2026-11-04: grouped CV and shortcut analysis** (advisor-suggested follow-up steps 1 and 2).
- `scripts/grouped_cv.py`: stratified program-disjoint 5-fold CV × 3 repeats, every program tested once
  per repeat; per-program majority vote; cluster-bootstrap intervals over programs.
  - Transformer: row F1 0.866 (95% CI 0.78–0.91), 87% of programs correct.
  - RF: row F1 0.903 (0.82–0.95), 91% of programs. RF > Transformer in 11 of 15 folds (+0.034).
  - 1-NN: row F1 0.772 (0.71–0.85), 80% of programs.
  - Single 20-program folds range from F1 0.72 to 1.00, so the earlier 5-seed hash numbers were noisy.
- `scripts/shortcut_analysis.py`:
  - 11 of 32 non-time columns are constant across the whole dataset (no information).
  - `static_prio` alone (depth-3 tree) gets F1 0.884 / 88% of programs, about the full Transformer.
    It is not a priority: a monotonic counter (13,988–31,855). Malware programs cluster on near-identical
    values (e.g. four at 22,191, four at 22,225); benign ones are spread out.
  - Column names look misaligned in general (`prio` ≈ 3.07e9, address-like).
  - RF ablation by importance: all 0.893 → no static_prio 0.861 → no top-5 0.745, then flat (~1-NN level).
  - No near-duplicate programs across IDs.

**2026-11-07: advisor feedback on the leakage results.** He considers the leakage part done. The two
open questions are now: is the surviving signal real, and does the architecture claim hold on a fairer test?
His requests:
1. Rerun the ID-disjoint CV with `static_prio` and the 11 constant columns removed, to test whether the
   surviving score is a collection artefact.
2. Find out what `static_prio` really is. In Linux it is 100–139 (default 120) and does not drift.
   - Plot it against time step for benign and malware programs separately.
   - Check whether it groups by recording session.
   - Compare the suspicious columns with the kernel `task_struct` field order to test for a header offset.
3. Tune the Transformer and RF with the same budget inside the ID-disjoint folds. The paper's Transformer
   sees one row at a time, so it cannot use the time sequence. A windowed model (consecutive time steps per
   program) would be a fairer test of attention.
4. Report program-level results: malware and benign counts, and per-program accuracy with CIs. Note that
   the intervals are wide with 100 programs.
5. Make Android the main testbed.
   - Check for near-duplicate or repackaged apps (same package prefix or family) across the split.
   - Use a family-disjoint split; get family labels with AVClass if they are missing.
   - Use a temporal split if dates exist.
6. On Android, run the same diagnostics: trivial baselines, NN distances and single-feature shallow trees.
   Then compare Transformer, RF and LightGBM on a learning curve over the number of training apps.
7. Start drafting the write-up around one table: each model × random / temporal / ID-disjoint split.
8. Do not try to reproduce the paper's RF = 0.79; just mention the discrepancy.

**2026-11-12: advisor step 1 (column audit and cleaned-feature CV).**
- Code changes:
  - `--drop-features` added to both training CLIs and `grouped_cv.py run`.
  - `grouped_cv.py run --splits` reuses another root's folds.
- `scripts/column_audit.py` (no training) → `runs/column_audit/`, plus figures 6–7.
- Header does not match the values:
  - Real priority values (112/114/120) sit in `shared_vm` = `end_data` = `maj_flt`, which are identical.
  - `lock` = `0xBF000000` (32-bit ARM `TASK_SIZE`); `task_size` = 0.
  - `prio` holds ARM user-space addresses.
  - No constant shift explains the header. The source is likely an Android (32-bit ARM) kernel.
- Recording-order evidence:
  - The first values of `static_prio`, `nvcsw`, `vm_truncate_count`, `map_count`, `exec_vm` and `utime` co-rise across programs (Spearman 0.65–0.89).
  - Sorted by `static_prio`, the labels form 18 runs (random: ~51, minimum 33 in 20k permutations).
  - Malware sits in blocks. Priority 112 appears only in malware (10 programs).
  - This suggests the classes were recorded in separate batches.
- Grouped CV without `static_prio` and the 11 constant columns (20 features), `runs/grouped_cv_clean/`:

  | Model | Row F1 | Programs correct |
  | --- | --- | --- |
  | Transformer | 0.866 → 0.837 | 87 → 83% |
  | RF | 0.903 → 0.871 | 91 → 88% |
  | 1-NN | 0.772 → 0.737 | 80 → 74% |

  RF > Transformer in 10/15 folds. Only a ~3-point drop, because the other counter-like columns still
  carry recording order.
- Also dropped the whole counter group (`nvcsw`, `utime`, `vm_truncate_count`, `map_count`, `exec_vm`;
  15 features + ms), `runs/grouped_cv_no_counters/`:

  | Model | Row F1 | Programs correct |
  | --- | --- | --- |
  | Transformer | 0.837 → 0.671 | 83 → 69% |
  | RF | 0.871 → 0.727 | 88 → 76% |
  | 1-NN | 0.737 → 0.644 | 74 → 70% |

  - F1 fell in all 15 folds. RF > Transformer in 12/15 folds (+0.062).
  - Most of the surviving score depends on recording-order-like columns.
  - Caveats: no random-drop control has been run, and `shared_vm` (value 112 is malware-only) remains.

**2026-11-13: Android leakage audit** (`android_baseline/scripts/09_leakage_audit.py` → `android_baseline/out/leakage_audit/`, no training).
- Identifiers: `app_id` is the package name. `group_key` hashes the recording CSV, not the APK. The zips' `*_apk_list.txt` hold only CSV names.
  - No APK hashes, family labels or collection dates, so AVClass and a temporal split are not possible from the dataset alone.
  - Possible route: look up package names in AndroZoo (needs an API key) to get APK SHA-256s, then run AVClass.
- Package prefixes (first two components): 193 groups with 2+ apps, covering 632 apps.
  - Clear malware families: `com.android.app2533xx` (37), `com.iapp` (24), `xsld.mbb` (21), `twz.yygame` (19), `psg.nll` (11), `com.qq` (10). Each is spread over 4–5 folds.
  - Apps with a same-prefix sibling in training are *not* classified better: malware 96.5% vs 97.5% without, benign 98.0% vs 97.5%.
  - Most malware has random package names, so prefixes cannot reveal most family relations.
- Recording clock: every app's recording starts 30–48 s after boot (PIDs ~4.5k–5k), so the device was reset per app. There is no cross-app session clock as on Kaggle.
  - Uptime at first sample differs by class: median 33 s benign vs 37 s malware, AUC strength 0.82. The collection procedure differed systematically between classes.
  - The clock columns are already excluded from the default 92-feature set.
  - The apk-list order is unrelated to uptime (Spearman about 0.03), so it is not recording order.

**2026-11-15: Android prefix-disjoint split** (`android_baseline/scripts/10_prefix_split.py`).
- LightGBM, 92 features, apps sharing a package prefix kept together (3,782 units):
  - F1 0.9672 ± 0.0038 vs 0.9681 ± 0.0032 app-disjoint;
  - app vote 97.3% vs 97.5%.
- No measurable sibling leakage for name-visible families. Families like `xsld.mbb` are still 100% correct with no sibling in training.
- Random-named families remain untested; that needs APK hashes and AVClass.

**2026-11-16: Android Kaggle-style diagnostics** (`android_baseline/scripts/11_diagnostics.py`; 60 rows/app, 92 features).
- 1-NN app vote accuracy: 99.9% on the row split vs 92.2% app-disjoint. LightGBM gets 100% vs 97.5%.
- Nearest training row from the same app: 47.6% on the row split, but exact copies are about 0% (Kaggle had 50–57%).
- The best single feature (`mm_struct_hiwater_rss`, depth-3 tree) gets 88.5% of unseen apps right.
  - The top singles are memory-layout and size columns.
  - Header names are unreliable on Android too (e.g. `task_size` holds small integers).

**2026-11-22: all paper baselines under every split** (for the progress report; malware = positive).
- Ran GB, SVM, 1D-CNN and LSTM (paper defaults, CPU) on the same splits as the Transformer/RF/1-NN:
  `runs/baselines_row_paper_models`, `runs/baselines_hash_paper_models` (5 seeds each, reusing the
  `runpod-results/runs/paper_*_five` splits), and the 15 grouped-CV folds in `runs/grouped_cv`.
- `grouped_cv.py summarize` now also reports pooled accuracy, precision and recall; `svm`, `cnn`, `lstm` added to `run`.
- Row-split F1 (paper value in brackets): GB 0.9994 (0.77), SVM 0.985 (0.75), CNN 0.9998 (0.90),
  LSTM 0.998 (0.93). The paper's baseline numbers are not reproduced; every baseline is near-perfect on the row split.
- Grouped CV, pooled row F1 / programs correct: RF 0.903 / 91%, GB 0.896 / 90%, Transformer 0.866 / 87%,
  CNN 0.864 / 88%, SVM 0.839 / 85%, 1-NN 0.772 / 80%, LSTM 0.723 / 75%.
  Fold wins against the Transformer: GB 12/15, RF 11/15, CNN 9/15, SVM 4/15, LSTM 1/15.
- LSTM is the least stable model (fold F1 SD 0.11). Its weak score may reflect the paper's untuned setup
  (row read as a 33-step sequence) rather than the architecture as such.
- Android LightGBM (92 features, 5 folds) precision/recall now computed: app-disjoint per row
  acc 0.962, prec 0.972, rec 0.965, F1 0.968; per app (vote) acc 0.975, prec 0.985, rec 0.974, F1 0.980.

**2026-11-29: paper Transformer on the Android PCB dataset** (`android_baseline/scripts/12_transformer.py`, `13_compare.py`; details in `android_baseline/README.md`).
- The paper's Transformer, LightGBM and RF on LightGBM's exact app-disjoint folds, with training rows capped at 200 per app, plus a learning curve (250–3,000 training apps). 90 runs on a RunPod RTX 3090.
- App-disjoint row F1 / app accuracy (4,222 apps): LightGBM 0.966 / 97.2%, RF 0.964 / 97.0%, Transformer 0.956 / 96.8% (signed-log scaling) and 0.953 / 96.6% (Min-Max, as in the paper).
- LightGBM beats the Transformer on row F1 in 5/5 folds. At the app level the difference is under 1 point (vs the log Transformer: +0.45, 95% CI −0.02 to +0.92). RF and the Transformer are indistinguishable.
- Row split: LightGBM 0.998, Transformer 0.977 row F1. The leakage gap is 3.1 vs 2.3 points.
- Learning curve: at 250 training apps the Transformer has the best app accuracy (94.2% vs 93.3% LightGBM, 92.5% RF). From 500 apps on, the trees are level or ahead. One seed, so this needs repeating before it is a claim.
- Conclusion: on a larger, harder dataset the architecture again gives no advantage over default tree ensembles, but the gap is small. The Kaggle-size gap (3–4 points) does not appear here.

**2026-12-02: random-column control for the counter-group ablation** (`scripts/random_column_control.py` → `runs/random_column_control/`; advisor follow-up after the Android results).
- Setup: RF on the 15 grouped-CV folds. The 11 constant columns are always dropped. The 21 informative columns form 19 units (`shared_vm` = `end_data` = `maj_flt` count as one). Each of 200 distinct random draws drops 6 units. The counter-set run reproduces `runs/grouped_cv_no_counters` exactly (F1 0.7269, 76%).
- Constants only: F1 0.907, 91.3% of programs. Random 6-unit drops: median F1 0.887 (5th–95th percentile 0.807–0.917, minimum 0.765), median 89.3% of programs (minimum 77.0%).
- Counter group: F1 0.727, 76.0% of programs. That is below all 200 random draws on both metrics (empirical p < 1/201), and 4 F1 points below the worst draw.
- Dose-response: the more counter columns a draw contains, the lower its F1 (mean 0.897 with none, 0.831 with four). The 15 draws containing no counter column all stay at or above 0.881. All 8 worst draws contain `static_prio`.
- Priority unit (112 only in malware), item 2: alone F1 0.880 / 88.0% (mid-distribution, 78 of 200 draws are at or below it). With the counters: 0.724 / 74.7%, so it adds little on top of the counters.
- Conclusion: the counter group carries far more of the program-disjoint signal than a random set of six columns. This does not show why. Recording order is still inferred from the co-rising values and class runs.

**2026-12-02: session check (do recording batches contain both classes?)** (`scripts/session_check.py` → `runs/session_check/`; no training).
- The CSV has no session, date or device column, so the order is reconstructed from first counter values. There are no resets: first `static_prio` runs from 13,988 to 30,039, below Linux's default pid_max of 32,768. It may be a PID (hypothesis).
- Agreement with the `static_prio` order: `nvcsw` ρ 0.89, others 0.65–0.73. Label runs: 18 by `static_prio`, 38 by the consensus rank of all six counters (random 51; P(≤ 38) = 0.006).
- Labels along the `static_prio` order (M = malware, b = benign):
  `MMMMMMMMMMMMMMMMbMMMMMMMMMMMMMbbMMbbMbbMbbMMMbMbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbMMMMMbMMMMMMMMbbbbbbbb`
  This shows an early malware block, then a stretch where the classes interleave, a long benign block, a second malware block and a benign tail.
- Gap batches: at every threshold (25–1,000 `static_prio` units), at least one batch contains both classes. At 100–200 units, 48–58 programs sit in mixed batches, but the largest is lopsided (32 malware / 5–6 benign).
- Answer to the advisor's question: the label is not fully confounded with the reconstructed batch, but it is strongly clustered.
- Model accuracy by neighbourhood (k = 10 nearest programs in the order; mixed = under 80% same label; 41 mixed, 59 single-class):
  - All features: RF 94% vs 87%, Transformer 91% vs 82% (single-class vs mixed).
  - Without the counter group the gap disappears (RF 76% vs 76%).
  - Pattern is the same for k = 6 and 20. The gaps are not significant individually (bootstrap CI RF +6.8 [−3.1, +18.2] points), so this is consistent with the counters helping mainly where position in the order predicts the label, not proof.

**2026-12-02: Android collection-artifact audit** (`android_baseline/scripts/14_artifact_audit.py`; no training; details in `android_baseline/README.md`).
- Columns:
  - 20 of 92 near-constant, 5 duplicate groups, 7 rising-only.
  - Header names often do not match the values (`map_count` holds addresses, `task_size` small integers).
- No drift with apk-list order. The Kaggle batch analysis is not possible: the device is reset per app, so there is no cross-app clock.
- Boot timing (AUC 0.82) does not appear to drive the score.
  - No kept feature tracks it within a class (|ρ| ≤ 0.27).
  - Timing-balanced app accuracy is 0.965 vs 0.975 overall (LightGBM).
  - Benign-like early malware is not missed more often.
- New finding: process layout. 63% of malware apps run as 32-bit processes vs 13% of benign (`mm_struct_mmap_base` 2^32 vs 2^39; address columns carry it too).
  - Every model is worst on 32-bit benign (87–89%) and 64-bit malware (92–94%).
  - Layout-balanced accuracy: LightGBM 0.953, RF 0.945, Transformer 0.944, vs 0.975 / 0.970 / 0.968 overall.
  - About 2–2.5 points are consistent with a layout (likely app-age) shortcut. The ranking of models is unchanged.
  - This is an association. Retraining without the layout columns would test it.

**2026-12-02: provenance check: is Kaggle drawn from the Android PCB dataset?** (`scripts/provenance_check.py` → `runs/provenance/`; advisor item 2; no training).
- Shared apps: 4 of Kaggle's 50 named benign apps are also in Android (`com.kvadgroup.photostudio`, `audio.mp3.music.player`, `example.matharithmetics`, `com.medicaljoyworks.prognosis`). 15 share a package prefix. These are popular apps, so overlap is expected.
- Same-app values: none of Kaggle's distinctive values (> 1e5; 131–335 per app) occur anywhere in the Android recording of the same app. The same app was recorded separately.
- Global search: 61.0% of Kaggle values in [1e5, 2^24) occur somewhere in the 17.9M distinct Android values, but so do 60.5–60.7% of shifted control values. The hits are chance, and there are no shared rows.
- Kernel and architecture differ:
  - Kaggle `lock` = 0xBF000000 (32-bit ARM TASK_SIZE), and `prio` holds 32-bit user addresses (0xB6F02000–0xB6FFE000).
  - Android has a 64-bit layout (`mmap_base` 2^39) plus 32-bit compat processes (2^32). 0xBF000000 never occurs.
- Header field history:
  - Kaggle lists `vm_truncate_count` (removed by "mm: Remove i_mmap_lock lockbreak", 2011) and `fs_excl` (removed in the 3.1 cycle, 2011).
  - Android lists `vmacache_seqnum` (added in the 3.15 cycle, 2014).
  - So the Kaggle kernel predates mid-2011 and the Android kernel is 2014 or later. The release tags are not yet confirmed from a kernel git tree, and header names are unreliable in both datasets.
- Same-named columns differ by orders of magnitude (for example Kaggle `nvcsw` median 347k vs Android 1.1k; `utime` 384k vs 46). The closest Android column by distribution is semantically unrelated (Kaggle `nvcsw` ~ Android `locked_vm`).
  - The only plausible shared quantity is process priority: Kaggle 112/114/120, Android `prio` median 116.
  - Item 7 (train on one dataset, test on the other) has no usable feature mapping.
- Conclusion: Kaggle is not a relabelled subset of the Android PCB dataset. They come from different kernels and architectures (32-bit ARM, 2011 or earlier, vs arm64, 2014 or later). "Same lab" cannot be settled from the data, and the Kaggle page description could not be read (it needs JavaScript).

**2026-12-24: early detection on Android** (`android_baseline/scripts/15_early_detection.py` → `android_baseline/out/early_detection/`; advisor item 6; no training).
- Setup: saved app-disjoint predictions (K200 runs, 4,222 apps) re-scored on part of each app; majority vote, ties = malware. One sweep (snapshot of all threads) is about one second; median 23 sweeps per app.
- App accuracy after 1 / 2 / 5 / all sweeps: LightGBM 94.6 / 96.6 / 97.3 / 97.2; RF 94.9 / 96.8 / 97.0 / 97.0; Transformer (log) 91.8 / 95.4 / 96.8 / 96.8; Transformer (Min-Max) 90.2 / 94.7 / 96.3 / 96.6.
- Within 1 point of final accuracy: 2 sweeps for the trees, 3 for the Transformers.
- After one sweep LightGBM leads the log Transformer by 2.8 points (95% CI 2.2 to 3.5); by 10 sweeps the gap is 0.4 (−0.1 to 0.8).
- Early errors are mostly benign apps called malware: after one sweep, benign accuracy is 92.5% (LightGBM) vs 86.6% (log) and 82.3% (Min-Max).
- Row counts mislead. The first 10 sampled rows give 64–74%, but 10 random rows from the first sweep give 89–94% and 10 random rows from the whole recording 96.6–97.2%. The first rows are whichever threads are listed first, so report sweeps, not first-k rows.
- Conclusion: no early-detection advantage for the Transformer; it needs slightly more data than the trees. One training seed, and the models were trained on whole recordings.
- Consequence for item 5: accuracy is flat after about 5 sweeps, so a windowed model should be compared on short windows (1–3 sweeps), where there is headroom.

## Current answer to the research question

- Row-split near-perfection is a split artefact: about 12 F1 points of the paper-style score come from
  program overlap between train and test.
- About 0.87–0.90 row F1 (87–91% of programs) survives program-disjoint evaluation, with wide intervals
  (only 100 programs).
- The architecture does not help: a default RF is at least as good as the Transformer under every split.
- Caution: much of the surviving score comes from one or a few columns of unknown meaning, which may
  reflect collection conditions rather than behaviour. "The Transformer learns malware" is not supported;
  "the data is separable by simple models, largely via one column" is.
- Update 2026-11-12:
  - Those columns behave like recording-order counters, and the classes look recorded in batches.
  - Without the counter group, unseen-program accuracy falls to 69% (Transformer) and 76% (RF).
- Update 2026-11-29: the Android dataset (4,222 apps) gives the same answer with tighter intervals. The
  Transformer is within about 1 point of LightGBM and RF at the app level, never ahead with all training
  apps, and ahead only at 250 apps (one seed).

## Open questions

- What is `static_prio` really? Could the CSV header be shifted relative to the kernel `task_struct` fields?
  Check the dataset's Kaggle page / original source for the true column order.
- Does the Transformer also depend on `static_prio`? (Retrain without it under grouped CV; about 15 CPU minutes.)
- Are the clustered malware programs variants of one family (APK names in `hash` might help)?
- Is the 9-program error set (shared by RF and Transformer) explainable, e.g. all benign with low
  `static_prio`?

## Advisor's list (2026-12-02, after the Android Transformer results)

Narrative for the paper (advisor): leakage inflates the result; most of what survives on the original
dataset is a recording artifact; on a larger dataset with proper splits the Transformer gives no advantage
over default tree ensembles. The paper is being written by the student in `paper/` (scaffold + `FACTS.md`).

| # | Item | Status |
|---|---|---|
| a | Random-column control (Kaggle, 50+ draws) | Done 2026-12-02 (200 draws) |
| b | Drop the priority column (112 only in malware) | Done 2026-12-02 (in the control run) |
| c | Do recording sessions contain both classes? | Done 2026-12-02 (not fully confounded; strongly clustered) |
| 1 | Same checks on Android | Done 2026-12-02 (plus 32/64-bit layout finding) |
| 2 | Is Kaggle from the Android dataset / same lab? | Done 2026-12-02 (independent; lab unknown) |
| 3 | Family-disjoint (AVClass) and temporal splits on Android | Blocked: no hashes, dates or families in the release; feasibility check (AndroZoo name matching) pending |
| 4 | Learning curve with at least 5 seeds and different subsets | Not started (RunPod) |
| 5 | Windowed Transformer vs trees on window statistics | Not started (needs design spec; model is row-wise) |
| 6 | Rows per app needed (early detection) | Done 2026-12-24 (2 sweeps for trees, 3 for the Transformer) |
| 7 | Train on one dataset, test on the other | Infeasible: no feature mapping (provenance check) |

Optional, not on the advisor's list (ask him first): retrain without layout-revealing columns or within one
layout; tuned comparison with equal budgets; Transformer without `static_prio` under grouped CV.

## Where things are

- Results and methods: `docs/REPRODUCTION_RESULTS.md` (sections "Leakage analysis", "Grouped
  cross-validation", "What the program-disjoint score relies on").
- Figures: `docs/figures/leakage/`.
- Run outputs (git-ignored, regenerable with commands in the results doc): `runs/baselines_*_knn_rf`,
  `runs/temporal/`, `runs/nn_distance/`, `runs/grouped_cv/`, `runs/shortcut/`.
