# Progress & Preliminary Results Report

**Project:** Leakage-free re-evaluation of a Transformer for Linux malware detection
**Foundation paper:** O. Ananbeh and W. Alnozami, "Transformer-based deep learning framework for malware
detection in Linux environments using structured process-level features," *Journal of Computer Virology
and Hacking Techniques* 22:45, 2026. https://doi.org/10.1007/s11416-026-00629-w

**Research question:** How much of the reported performance survives leakage-free evaluation, and does the
architecture matter once it does?

## 1. Technical implementation summary

### Datasets

| Dataset | Source | Size | Role |
|---|---|---|---|
| Kaggle "Malware Detection" (the paper's dataset) | N. Saravana, https://www.kaggle.com/datasets/nsaravana/malware-detection (file `Malware dataset.csv`) | 100,000 rows, 35 columns; 100 programs × 1,000 time steps; 50 malware / 50 benign programs | Reproduction and baseline |
| Android PCB dataset | Alawneh & Alkofahi, Mendeley Data, https://doi.org/10.17632/s87267tpp3.1 | 4,222 apps after exclusions (1,608 benign, 2,614 malware); 8.0M sampled rows; 92 features | Harsher, larger testbed |

The Kaggle data has a structure the paper does not describe. Each row is one time step (`millisecond` 0–999) of
one program, identified by the `hash` column, and all rows of a program share its label. Rows of the same program
are near-duplicates, so **the program, not the row, is the real unit of evaluation**.

### Environment

- Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9, PyTorch 2.14 (CPU), LightGBM; TensorFlow 2.21 / Keras 3.15
  for the original-framework reproduction (run on a RunPod RTX A5000).
- Pinned requirements are in `requirements/`. All Kaggle experiments in this report run on a laptop CPU in
  minutes. The repository has 39 unit tests (`python -m unittest discover -s tests -t .`), all passing.

### Preprocessing

- Labels: malware = 1 (positive class), benign = 0. The `hash` identifier and the label are excluded from the input.
- All 33 numeric predictors are kept. An audit found no duplicate rows, missing values or non-finite values, so the
  paper's cleaning step (which it says removed 505 records) removes nothing from this copy of the file.
- Min-Max scaling is fitted on the training partition only and applied unchanged to validation and test.
- 64,000 / 16,000 / 20,000 rows for train / validation / test in every split. Validation is used only for
  early stopping of the neural models (patience 3, best checkpoint by validation loss).

### Models

All models use the paper's settings (scikit-learn defaults for the classical models).

| Model | Description |
|---|---|
| Transformer | Re-implementation of the paper's model in TensorFlow and PyTorch: each of the 33 features is a token, 2 encoder blocks, 8 heads, width 32, 14,049 parameters. Adam (lr 0.001), batch 64, ≤ 20 epochs. |
| Random Forest (RF) | 100 trees, default depth |
| Gradient Boosting (GB) | 100 trees, depth 3, lr 0.1 |
| SVM | RBF kernel, C = 1 |
| 1D-CNN, LSTM | The paper's baselines; both read one row's features as a sequence |
| 1-NN (not a paper baseline) | Copies the label of the single closest training row. It learns nothing, so it scores well only when test rows have near-copies in training. Used as a leakage probe. |
| LightGBM (Android only) | 300 trees max, 63 leaves, balanced class weights, early stopping |

### Evaluation protocols

1. **Row split (the paper's protocol):** a random 80/20 stratified split of rows. Every program appears in both
   training and test. Five seeds (42–46).
2. **Program-disjoint split:** 64 programs train, 16 validate, 20 test, with no program in two partitions. Five
   seeds. Each run tests only 20 programs, so the estimates are noisy.
3. **Grouped cross-validation:** stratified program-disjoint 5-fold CV, repeated 3 times (15 folds), so every
   program is tested once per repeat. Reported per row and per program (majority vote over a program's 1,000
   rows), with 95% intervals from a bootstrap over whole programs.

Every model is trained on exactly the same split files, so differences between models are not due to different data.

## 2. Baseline comparison

Malware is the positive class. Row-level metrics unless stated otherwise.

### Table 1: The paper's protocol (row split), against the paper's reported values

| Model | Paper: Acc / Prec / Rec / F1 | Ours: Accuracy | Precision | Recall | F1 (mean ± SD, 5 runs) |
|---|---|---|---|---|---|
| Transformer | 0.999 / 1.00 / 0.99 / 0.990 | 0.9999 | 0.9999 | 0.9998 | 0.9999 ± 0.0001 |
| LSTM | 0.931 / 0.94 / 0.92 / 0.930 | 0.9976 | 0.9966 | 0.9987 | 0.9976 ± 0.0020 |
| 1D-CNN | 0.906 / 0.92 / 0.89 / 0.900 | 0.9998 | 0.9997 | 0.9999 | 0.9998 ± 0.0002 |
| Random Forest | 0.838 / 0.85 / 0.82 / 0.790 | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| Gradient Boosting | 0.803 / 0.81 / 0.79 / 0.770 | 0.9994 | 0.9988 | 0.9999 | 0.9994 ± 0.0002 |
| SVM | 0.776 / 0.78 / 0.77 / 0.750 | 0.9846 | 0.9761 | 0.9935 | 0.9847 ± 0.0005 |
| 1-NN lookup | not in paper | 0.9998 | 0.9997 | 0.9999 | 0.9998 ± 0.0001 |

The Transformer result is reproduced. The baseline results are not: every baseline is near-perfect under the
paper's own protocol, including the RF the paper reports at F1 0.79. A 1-NN lookup that learns nothing matches the
Transformer.

### Table 2: Program-disjoint evaluation (grouped CV, 15 folds, all 100 programs tested 3 times)

| Model | Accuracy | Precision | Recall | F1 | Programs correct (95% CI) | Folds where it beats the Transformer |
|---|---|---|---|---|---|---|
| Random Forest | 0.903 | 0.907 | 0.899 | 0.903 | 91% (82–95) | 11 / 15 |
| Gradient Boosting | 0.894 | 0.881 | 0.913 | 0.896 | 90% (83–95) | 12 / 15 |
| **Transformer** | 0.865 | 0.859 | 0.874 | 0.866 | 87% (78–91) | — |
| 1D-CNN | 0.860 | 0.842 | 0.888 | 0.864 | 88% (79–92) | 9 / 15 |
| SVM | 0.833 | 0.811 | 0.869 | 0.839 | 85% (79–92) | 4 / 15 |
| 1-NN lookup | 0.767 | 0.757 | 0.789 | 0.772 | 80% (73–88) | — |
| LSTM | 0.741 | 0.778 | 0.676 | 0.723 | 75% (65–83) | 1 / 15 |

Row metrics are pooled over all test rows of a repeat and averaged over the 3 repeats. The single
program-disjoint splits (5 seeds, 20 test programs each) give the same ordering: RF 0.887, GB 0.881, Transformer
0.876, SVM 0.873, CNN 0.857, 1-NN 0.773, LSTM 0.730 F1, with run-to-run SDs of 0.04–0.12.

### Table 3: F1 by split for the main models

| Model | Row split | Temporal split (same programs, later time steps) | Program-disjoint (grouped CV) |
|---|---|---|---|
| Transformer | 0.9999 | 0.986 | 0.866 |
| Random Forest | 1.000 | 0.991 | 0.903 |
| 1-NN lookup | 0.9998 | 0.981 | 0.772 |

The temporal split trains on ms 0–639 and tests on ms 800–999 of every program (`millisecond` removed as a feature).

### Table 4: Harsher, larger dataset (Android PCB, LightGBM, 5 folds, mean ± SD)

| Split | Level | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random rows | row | 0.9981 | 0.9981 | 0.9988 | 0.9984 |
| Random rows | app (vote) | 1.000 | 1.000 | 1.000 | 1.000 |
| App-disjoint | row | 0.962 ± 0.004 | 0.972 ± 0.003 | 0.965 ± 0.007 | 0.968 ± 0.003 |
| App-disjoint | app (vote) | 0.975 ± 0.006 | 0.985 ± 0.006 | 0.974 ± 0.007 | 0.980 ± 0.005 |

App-disjoint folds have 844–845 test apps each. Clock-like columns that encode collection time are excluded.

## 3. Discussion

**The paper's headline score is mostly a product of its split.** Under the random row split, every program is in
both training and test. For 99.9% of test rows, the nearest training row comes from the same program, and 50–57%
of test rows have an exact copy in training. That is why a 1-NN lookup scores 0.9998, and why every baseline,
not only the Transformer, is near-perfect. The temporal split (later time steps of known programs) stays close to
the row split for the same reason. Only when programs are kept apart does the score drop, by about 12 F1 points for
the Transformer.

**The architecture does not help once leakage is removed.** Under grouped CV, RF and GB are the best models and beat
the Transformer in 11 and 12 of 15 folds. The Transformer is roughly level with the 1D-CNN. With only 100 programs
the program-level intervals overlap heavily, so the supported claim is that the Transformer is *not better* than
default tree ensembles, not that it is clearly worse. The paper's comparison favoured the Transformer because its
baselines were reported far below what they achieve on the same split.

**The surviving score may not reflect malware behaviour.** Diagnostics on the program-disjoint folds show that:

- A single column (`static_prio`) gets 88% of programs right on its own.
- Several columns do not contain what their names say. `static_prio` is a counter rising from 14k to 31k, and the
  real priorities sit in another column.
- A group of counter-like columns rises together across programs and sorts the classes into batches, which
  suggests recording order.
- Removing those columns lowers program accuracy to 69% (Transformer) and 76% (RF).

A random-column-drop control has not yet been run, so this remains a strong indication rather than a settled cause.

**The harsher dataset gives the same pattern with higher scores.** On Android, random rows again give near-perfect
results, and an app-disjoint split costs about 3 F1 points rather than 12. Keeping apps with the same package prefix
together (likely repackaged variants) changed F1 by less than 0.001. One caveat: the uptime at the first sample still
separates the classes (AUC 0.82), so collection differences exist here too.

**Limitations.**

- 100 programs is small. Per-fold F1 ranges from 0.72 to 1.00, so single-split results, including the paper's,
  should be read with caution.
- Baselines use default settings, as in the paper. A tuned comparison is planned.
- The neural models, like the paper's, see one row at a time and cannot use the time series.

## 4. Next steps

1. Train the Transformer on the Android dataset on the same app-disjoint folds as LightGBM, with a learning curve
   over the number of training apps.
2. Tune the Transformer and tree models with equal budgets inside the program-disjoint folds.
3. A windowed Transformer over consecutive time steps, to test attention over time rather than over features.
4. A family-disjoint Android split, using AndroZoo hashes and AVClass family labels.
5. A random-column-drop control for the counter-column ablation.

## Appendix: Code and reproducibility

- Repository: https://github.com/djsurt/Masters_project (branch `leakage-analysis`)
- Detailed methods and every result table: `docs/REPRODUCTION_RESULTS.md`; dated experiment log:
  `docs/RESEARCH_LOG.md`; figures: `docs/figures/leakage/`.
- Commands for the new baseline runs:

```
python -m malware_detection.baselines.experiments --models gb svm cnn lstm --split row --device cpu \
  --reference-root runpod-results/runs/paper_row_five --output-root runs/baselines_row_paper_models
python -m malware_detection.baselines.experiments --models gb svm cnn lstm --split hash --device cpu \
  --reference-root runpod-results/runs/paper_hash_five --output-root runs/baselines_hash_paper_models
python scripts/grouped_cv.py run --root runs/grouped_cv --models gb svm cnn lstm
python scripts/grouped_cv.py summarize --root runs/grouped_cv --models transformer rf gb svm cnn lstm knn
```
