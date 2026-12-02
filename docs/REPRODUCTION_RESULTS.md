# AnchorPaper reproduction results

This study reproduced the Transformer classifier described by Ananbeh and Alnozami in *Transformer-based deep learning framework for malware detection in Linux environments using structured process-level features* (2026). The reproduced model achieved a mean malware F1-score of **0.999850 ± 0.000128** under a stratified row split, consistent with the paper's finding of near-perfect performance on held-out records. However, when all observations belonging to each sample identifier were kept together, mean F1 fell to **0.876017 ± 0.042007**. This 12.383-percentage-point difference shows that the evaluation split materially changes the conclusion about generalization to previously unseen samples.

The main measured results below come from ten completed **TensorFlow** runs saved in this repository. A PyTorch port of the same architecture was then trained on the identical partitions as a cross-framework check; its ten runs are reported in a [separate section](#pytorch-replication) and lead to the same conclusions. The paper's five baseline models are included as published reference results. Newly trained random-forest and 1-nearest-neighbour results, together with a within-identifier temporal split, are reported separately in the [leakage analysis](#leakage-analysis).

## Dataset and experimental method

The local Kaggle dataset, `data/Malware dataset.csv`, contains 100,000 records: 50,000 malware and 50,000 benign. An audit found no duplicate records, missing values, or non-finite numeric predictors. The file contains 100 distinct values of the `hash` identifier, with 50 identifiers per class and exactly 1,000 records per identifier. Each identifier has one consistent label. Some identifiers are APK filenames, so “hash” here refers to the dataset's sample-identifier column rather than a guarantee that every value is a cryptographic hash.

All 33 numeric predictors were retained, including `millisecond`. The identifier and classification label were excluded from the model input, and the pipeline also excludes `classification_numeric` if present. Min-Max normalization was fitted on training data and then applied to validation and test data without refitting. No further feature selection or outlier removal was performed.

Two stratified splitting strategies were evaluated using seeds 42, 43, 44, 45, and 46. Each seed controls both partitioning and model initialization. First, 20% of the data units were held out for testing; 20% of the remaining units were reserved for validation. Both strategies therefore yielded 64,000 training, 16,000 validation, and 20,000 test records, with balanced classes in every partition.

| Strategy | Training identifiers | Validation identifiers | Test identifiers | Identifier overlap between any two partitions |
| --- | ---: | ---: | ---: | --- |
| Stratified row split | 100 | 100 | 100 | All 100 identifiers, in every run |
| Stratified hash split | 64 | 16 | 20 | None, in every run |

The row split evaluates new observations of sample identities that are already represented during training. The hash split evaluates observations of sample identities absent from training and validation. **Both evaluations calculate metrics per record**, rather than aggregating the 1,000 predictions for an identifier into one sample-level decision.

The implemented architecture treats the 33 scalar features as separate tokens, projects each token to width 32, and adds sinusoidal position encodings. Two encoder blocks each contain eight attention heads, a feed-forward hidden width of 32, residual connections, layer normalization, and dropout of 0.2. The final representation is flattened and passed to a sigmoid classifier. The model has 14,049 trainable parameters. This is an explicit interpretation of the paper's feature-level attention description: the paper does not fully specify tokenization or per-head width, so this implementation uses a shared scalar projection and a head width of four.

Training used Adam with learning rate 0.001, beta values 0.9 and 0.999, binary cross-entropy, batch size 64, and a maximum of 20 epochs. Early stopping used validation loss with patience three; the checkpoint with the lowest validation loss was evaluated on the test set. A predicted malware probability of at least 0.5 was classified as malware. The completed row-split runs trained for 10–15 epochs, and the hash-split runs for 4–8 epochs. Runs used a RunPod NVIDIA RTX A5000 in the recorded TensorFlow 2.21.0 environment; the saved checkpoints record Keras 3.15.1. The original paper reports TensorFlow 2.1.0/Keras 2.3.1 and CPU-only training, so training speed is not compared.

## Comparison with the original paper

The following table preserves the values printed in AnchorPaper's Tables 4 and 5 (PDF page 15). Published precision, recall, and accuracy come from Table 4; published F1 means and standard deviations come from Table 5. Reproduction values are arithmetic means across five runs, with **sample standard deviations** for F1 (`ddof=1`). The paper does not identify its standard-deviation convention. Malware is the positive class for all locally computed precision, recall, and F1 values.

| Source and evaluation | Model | Precision | Recall | F1, mean ± SD | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Paper, hold-out records | Transformer | 1.00 | 0.99 | 0.990 ± 0.002 | 0.999 |
| Paper, hold-out records | LSTM | 0.94 | 0.92 | 0.930 ± 0.004 | 0.931 |
| Paper, hold-out records | 1D-CNN | 0.92 | 0.89 | 0.900 ± 0.003 | 0.906 |
| Paper, hold-out records | Random Forest | 0.85 | 0.82 | 0.790 ± 0.004 | 0.838 |
| Paper, hold-out records | Gradient Boosting | 0.81 | 0.79 | 0.770 ± 0.005 | 0.803 |
| Paper, hold-out records | Support Vector Machine | 0.78 | 0.77 | 0.750 ± 0.005 | 0.776 |
| Reproduction, row split | Transformer | 0.999900 | 0.999800 | 0.999850 ± 0.000128 | 0.999850 |
| Reproduction, hash split | Transformer | 0.867707 | 0.888760 | 0.876017 ± 0.042007 | 0.873210 |

The row-split F1 is 0.009850 above the paper's reported five-run mean, a difference of **0.985 percentage points**. The hash-split F1 is 0.113983 below that published mean, or **11.398 percentage points**. The hash experiment addresses a stricter question than the paper's reported record-level hold-out evaluation, so this difference is not a like-for-like replication failure. Although the row-split reproduction exceeds every published baseline F1, those reference values do not establish that our Transformer outperforms baseline models on our exact partitions; that requires training and evaluating the baselines under the same protocol.

The paper's numerical presentation also limits precise comparison. Its Table 4 footnote and Figure 7 caption report TP = 9,858, TN = 10,028, FP = 11, and FN = 2. Using those stated counts gives precision **0.998885**, recall **0.999797**, F1 **0.999341**, and accuracy **0.999347**. This supports the paper's near-perfect accuracy claim, but the recall and F1 do not round to the 0.99 values printed in Table 4. The reproduced row-split mean F1 is only 0.000509 (0.051 percentage points) above this count-derived F1, which describes a single reported confusion matrix rather than a five-run mean. In addition, the classical baselines' listed F1 values are not the harmonic means of their listed precision and recall, and the Table 4 footnote says baseline accuracies were derived under an assumed balanced test set rather than reported from confusion matrices. The table above therefore retains the paper's published values and does not silently replace them with reconstructed figures.

## Measured results across seeds

Each test set contains 10,000 benign and 10,000 malware records. FP counts benign records predicted as malware; FN counts malware records predicted as benign. Corresponding true negatives and true positives are `10,000 - FP` and `10,000 - FN`.

| Split | Seed | Malware precision | Malware recall | Malware F1 | Accuracy | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Row | 42 | 0.999800 | 0.999900 | 0.999850 | 0.999850 | 2 | 1 |
| Row | 43 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 |
| Row | 44 | 0.999900 | 0.999800 | 0.999850 | 0.999850 | 1 | 2 |
| Row | 45 | 0.999900 | 0.999900 | 0.999900 | 0.999900 | 1 | 1 |
| Row | 46 | 0.999900 | 0.999400 | 0.999650 | 0.999650 | 1 | 6 |
| Hash | 42 | 0.800432 | 0.890000 | 0.842843 | 0.834050 | 2,219 | 1,100 |
| Hash | 43 | 0.949552 | 0.816900 | 0.878245 | 0.886750 | 434 | 1,831 |
| Hash | 44 | 0.776283 | 0.883100 | 0.826254 | 0.814300 | 2,545 | 1,169 |
| Hash | 45 | 0.911605 | 0.942600 | 0.926844 | 0.925600 | 914 | 574 |
| Hash | 46 | 0.900662 | 0.911200 | 0.905900 | 0.905350 | 1,005 | 888 |

The row-split runs made between zero and seven errors per 20,000 test records. Their F1 varied only from 0.999650 to 1.000000. Hash-split runs made between 1,488 and 3,714 errors, with F1 ranging from 0.826254 to 0.926844. Mean macro-F1 was 0.999850 for the row split and 0.872813 for the hash split. Accuracy was 0.999850 ± 0.000127 and 0.873210 ± 0.047342, respectively. All displayed statistics are rounded after calculation from individual predictions; the means are not calculated from rounded table entries or from pooled confusion matrices.

## PyTorch replication

The same architecture was ported to PyTorch ([model](../malware_detection/pytorch/model.py), [training pipeline](../malware_detection/pytorch/train.py)) and trained from scratch with the same hyperparameters, early-stopping rule, and threshold. Each run reused the saved TensorFlow `split.csv` for its seed, so both frameworks were trained, validated, and tested on exactly the same rows, with the test set in the same order. Runs used a RunPod NVIDIA GeForce RTX 3090 with PyTorch 2.8.0 (CUDA 12.8) and Python 3.12.3. Identical seed numbers do not give identical initial weights across frameworks, so the comparison is between independently trained models evaluated on shared partitions.

| Split | Framework | Malware precision | Malware recall | Malware F1, mean ± SD | Accuracy, mean ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| Row | TensorFlow | 0.999900 | 0.999800 | 0.999850 ± 0.000128 | 0.999850 ± 0.000127 |
| Row | PyTorch | 0.999980 | 0.999900 | 0.999940 ± 0.000134 | 0.999940 ± 0.000134 |
| Hash | TensorFlow | 0.867707 | 0.888760 | 0.876017 ± 0.042007 | 0.873210 ± 0.047342 |
| Hash | PyTorch | 0.868841 | 0.861920 | 0.861938 ± 0.054682 | 0.861130 ± 0.057519 |

| Split | Seed | PyTorch malware F1 | TensorFlow malware F1 | PyTorch FP | PyTorch FN | Prediction agreement | PyTorch epochs (best) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Row | 42 | 1.000000 | 0.999850 | 0 | 0 | 0.9999 | 15 (11) |
| Row | 43 | 1.000000 | 1.000000 | 0 | 0 | 1.0000 | 20 (19) |
| Row | 44 | 1.000000 | 0.999850 | 0 | 0 | 0.9999 | 14 (10) |
| Row | 45 | 0.999700 | 0.999900 | 1 | 5 | 0.9997 | 11 (7) |
| Row | 46 | 1.000000 | 0.999650 | 0 | 0 | 0.9997 | 14 (10) |
| Hash | 42 | 0.795627 | 0.842843 | 1,677 | 2,286 | 0.8966 | 6 (2) |
| Hash | 43 | 0.884075 | 0.878245 | 175 | 1,939 | 0.9792 | 4 (0) |
| Hash | 44 | 0.815596 | 0.826254 | 2,804 | 1,183 | 0.9701 | 4 (0) |
| Hash | 45 | 0.886839 | 0.926844 | 1,824 | 580 | 0.9331 | 4 (0) |
| Hash | 46 | 0.927554 | 0.905900 | 503 | 916 | 0.9468 | 14 (10) |

Prediction agreement is the fraction of the 20,000 test records on which the two frameworks' models assign the same class. Epochs are counted from zero; "best" is the epoch whose checkpoint was evaluated.

The PyTorch results reproduce both TensorFlow findings. On the row split, four of five runs classified all 20,000 test records correctly and the fifth made six errors; the two frameworks agree on at least 99.97% of test records in every run. On the hash split, mean F1 fell by 13.800 percentage points relative to the row split, compared with 12.383 points in TensorFlow. The PyTorch hash-split mean is 1.408 points below TensorFlow's, but PyTorch is higher for two seeds and lower for three, and the difference is small relative to the seed-to-seed standard deviation of either framework. Five paired runs cannot distinguish the two implementations, so this gap should not be read as a framework effect.

The PyTorch training histories also show how quickly the hash-split models stop generalizing to new identities. In three of five hash-split runs, the lowest validation loss occurred after the first epoch. For seed 44, training accuracy rose from 0.895 to 0.998 over four epochs while validation loss rose from 0.247 to 0.820. The saved TensorFlow metrics do not record the selected epoch, so this pattern cannot be compared directly across frameworks.

## Interpretation and limitations

The reproduction supports the original paper's central observation that a small Transformer can classify held-out records from this dataset with near-perfect performance. It also shows that this result is sensitive to how records are partitioned. Keeping identities together lowers mean F1 by 12.383 percentage points and increases variation across seeds. The direct split audit confirms that row-split test observations share sample identities with training observations even though the identifier itself is excluded from the predictors. Correlated observations and sample-specific feature patterns can therefore make row-level performance optimistic for the task of detecting previously unseen samples. These experiments show the association with split strategy; they do not isolate a particular memorization mechanism.

Several factors prevent claiming an exact replication. The paper reports removing 505 records and evaluating 19,899 test records after cleaning, whereas the local file retains all 100,000 complete, distinct records. The paper discusses correlation filtering, importance-based selection, and outlier treatment without fully specifying a reproducible final procedure; this implementation uses all 33 predictors. Tokenization and per-head width are explicit local architectural choices. Framework versions, hardware, exact partitions, and possibly preprocessing therefore differ. The separate validation subset follows the paper's Section 3.8; it differs from the authors' released notebook, which uses its test partition during validation. Locally, preprocessing is fitted only on training observations.

The hash split still evaluates only 20 held-out identifiers per run, with many correlated records per identifier. Repeated splits can reuse identifiers across runs, and the seed affects both initialization and partition membership. Consequently, the reported standard deviations describe variation across these five runs, rather than uncertainty from five independently collected datasets. No significance test against the paper's aggregate results is justified by these artifacts. Hash-held-out performance measures new identities within this one dataset; it does not establish generalization to new collection environments, malware families, future threats, or deployment prevalence. The source paper also acknowledges incomplete documentation of the collection environment and label verification. No external-dataset evaluation or architectural ablation is included in the measured results above; matched baseline comparisons follow in the leakage analysis.

## Leakage analysis

This section asks how much of the reported performance survives an evaluation without identifier leakage, and whether the architecture matters once it does. It adds three measurements: simple models under every split, the distance from each test row to the training set, and a split between the two extremes that holds out later observations of the same identifiers.

### Method

**Splits.** The row and hash experiments reuse the saved Transformer partitions for seeds 42–46, so every model is evaluated on exactly the same rows. The new **within-identifier temporal split** keeps all 100 identifiers in every partition but separates them in time: for each identifier, observations at `millisecond` 0–639 are used for training, 640–799 for validation, and 800–999 for testing, giving the same 64,000 / 16,000 / 20,000 rows as the other splits. The validation block therefore acts as a 160-observation gap between training and test rows. The split is deterministic. `millisecond` is removed from the predictors in this mode (32 features), because every test value would lie outside the training range.

**Models.** The Transformer row and hash results are the TensorFlow runs above. The temporal Transformer runs use the PyTorch port with the same hyperparameters and early-stopping rule, five seeds, trained on CPU (PyTorch 2.14.1, scikit-learn 1.9.1, Python 3.13.9). The random forest uses the paper-era defaults in [models.py](../malware_detection/baselines/models.py). **1-NN** is not one of the paper's baselines: it stores the training rows and copies the label of the single closest one (Euclidean distance on the Min-Max features). It learns nothing, so it can score well only when test rows have near-copies in training. Both classical models are fitted on the training partition alone and use the same predictors as the Transformer for each split. Because the temporal split has no randomness and 1-NN has no initialization, temporal 1-NN is a single run, and the temporal standard deviations reflect model initialization only.

**Distance.** For every test row, [nearest_neighbor_distance.py](../scripts/nearest_neighbor_distance.py) measures the Euclidean distance to the nearest training row from the same identifier and to the nearest training row from any other identifier. Features are Min-Max scaled on training rows, and `millisecond` is excluded under every split so the distance reflects process measurements rather than the time counter.

### F1 under each split

| Model | Row split | Within-ID temporal split | Hash split |
| --- | ---: | ---: | ---: |
| Transformer | 0.999850 ± 0.000128 | 0.986057 ± 0.007803 | 0.876017 ± 0.042007 |
| Random forest | 1.000000 ± 0.000000 | 0.991069 ± 0.001844 | 0.887227 ± 0.044802 |
| 1-NN (lookup only) | 0.999780 ± 0.000125 | 0.980903 (one run) | 0.772987 ± 0.066468 |

Malware F1 per record, mean ± sample SD over five runs.

| Model | Split | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random forest | Row | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Random forest | Temporal | 0.988163 | 0.992443 | 0.990613 | 0.991325 | 0.992799 |
| Random forest | Hash | 0.864497 | 0.896491 | 0.833594 | 0.954680 | 0.886874 |
| 1-NN | Row | 0.999600 | 0.999850 | 0.999850 | 0.999900 | 0.999700 |
| 1-NN | Hash | 0.796607 | 0.757929 | 0.698000 | 0.738901 | 0.873499 |
| Transformer (PyTorch) | Temporal | 0.997599 | 0.987599 | 0.987115 | 0.980835 | 0.977138 |

![Malware F1 for the Transformer, random forest and 1-NN under the row, temporal and hash splits](figures/leakage/figure_4_f1_by_split.png)

### Distance from test rows to the training set

| Measure (range over seeds) | Row split | Temporal split | Hash split |
| --- | ---: | ---: | ---: |
| Median distance to nearest training row | 0.0000 | 0.1059 | 0.2278–0.2925 |
| 90th-percentile distance | 0.0022–0.0024 | 0.4785 | 0.3923–0.6485 |
| Test rows identical to a training row | 50.5–56.9% | 12.8% | 0% |
| Nearest training row is from the same identifier | 99.88–99.94% | 80.2% | 0% |
| Nearest training row has the correct label | 99.96–100.00% | 98.1% | 69.1–86.1% |
| Nearest *other-identifier* row has the correct label | 79.0–79.9% | 79.6% | 69.1–86.1% |

![Cumulative distribution of nearest-training-row distance under each split](figures/leakage/figure_5_nearest_neighbor_distance.png)

The figure pools the five row-split and five hash-split seeds; the temporal split is a single partition. Distances at or below 0.0001 are drawn at the left edge.

### Interpretation

**The near-perfect row-split score does not require the Transformer.** A 1-NN lookup reaches 0.999780 F1 under the row split, and the random forest classified all 100,000 test records across the five seeds correctly. The distance analysis shows why: for 99.9% of row-split test records, the closest training record belongs to the same identifier, and more than half have an identical copy in training. A row-split score therefore cannot distinguish a model that learned general malware behaviour from one that recognizes identifiers it has already seen. This does not show that the Transformer itself memorizes; it shows that this evaluation cannot tell.

**The paper's baseline gap is not reproduced under a row split.** The paper reports random-forest F1 of 0.79 on hold-out records; under the local row split, the same default random forest scores 1.000000. The paper's undocumented feature selection and outlier treatment could contribute, so this result does not identify the cause, but the published Transformer-over-baseline margin is not supported on these partitions.

**The temporal split lies close to the row split.** All three models lose less than 2 points of F1 (0.9 for the random forest, 1.4 for the Transformer, 1.9 for 1-NN) when tested on later observations of known identifiers, compared with 11–23 points when the identifiers are unseen. Later observations stay close to earlier ones from the same process: 80% of temporal test records are still nearest to their own identifier. Five identifiers have process features that never change; all 1,000 of their test records are classified correctly by every temporal run of all three models, but excluding them leaves 1-NN accuracy at 97.99%, so they do not explain the result.

**Once identifiers are held out, the architecture shows no advantage.** On identical hash-split partitions, the random forest averages 0.887 against the Transformer's 0.876. The random forest is higher in four of five seeds, with a mean paired difference of +0.011 F1, which is small relative to the seed-to-seed standard deviation of about 0.04. Five runs cannot establish an ordering between the two models, but they give no evidence that the Transformer is better. 1-NN is about 10 points lower on unseen identifiers, so trained models do capture signal that carries across identifiers beyond nearest-row lookup.

In summary, about 0.88 F1 survives identifier-disjoint evaluation. The remaining 12 points of the row-split score are associated with identifier overlap between training and test data. A default random forest matches the Transformer at both levels.

### Limitations of the leakage analysis

Only the random forest and 1-NN were retrained; gradient boosting, SVM, 1D-CNN, and LSTM have not been run on these partitions. The temporal Transformer results come from the PyTorch port while its row and hash results come from TensorFlow; the [PyTorch replication](#pytorch-replication) found the two implementations indistinguishable on shared partitions. All metrics are per record. The limitations of the hash split described above, including the 20 held-out identifiers per run, apply equally here. Run outputs are written to the git-ignored `runs/` directory and can be regenerated with:

```bash
python -m malware_detection.baselines.experiments --models knn rf --split row \
  --reference-root runpod-results/runs/paper_row_five --output-root runs/baselines_row_knn_rf --n-jobs -1
python -m malware_detection.baselines.experiments --models knn rf --split hash \
  --reference-root runpod-results/runs/paper_hash_five --output-root runs/baselines_hash_knn_rf --n-jobs -1
python -m malware_detection.baselines.train --model knn --split temporal --n-jobs -1 --output runs/temporal/knn/seed_42
for seed in 42 43 44 45 46; do
  python -m malware_detection.baselines.train --model rf --split temporal --seed $seed --n-jobs -1 \
    --output runs/temporal/rf/seed_$seed
  python -m malware_detection.pytorch.train --split temporal --seed $seed --device cpu \
    --output runs/temporal/transformer/seed_$seed
done
python scripts/nearest_neighbor_distance.py --output runs/nn_distance
python scripts/plot_leakage_figures.py
```

### Grouped cross-validation: every program tested once

The five random hash splits test only 20 programs each, and programs recur across seeds. To obtain one estimate based on all 100 programs, [grouped_cv.py](../scripts/grouped_cv.py) runs a stratified, program-disjoint 5-fold cross-validation, repeated three times with different fold assignments. Each fold tests 10 malware and 10 benign programs; of the remaining 80, 16 are held out for Transformer early stopping and 64 are used for training, the same proportions as the hash split. Each of the 15 folds is trained once per model. Besides row-level F1, each program is scored by majority vote over its 1,000 rows. The 95% intervals come from a cluster bootstrap over the 100 programs of the first repeat, because rows from one program are not independent.

| Model | Pooled row F1 (mean of 3 repeats) | Row F1 95% interval | Programs correct (majority vote) | Programs-correct 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Transformer (PyTorch) | 0.866 | 0.784–0.911 | 87.3% | 78–91% |
| Random forest | 0.903 | 0.820–0.948 | 91.0% | 82–95% |
| 1-NN (lookup only) | 0.772 | 0.706–0.854 | 80.0% | 73–88% |

Per-fold F1 varies from 0.72 to 1.00 for the Transformer and from 0.75 to 1.00 for the random forest, so any single 20-program split is a noisy estimate. On the same folds, the random forest scored higher than the Transformer in 11 of 15 folds (mean paired difference +0.034 F1). The intervals overlap, and folds from different repeats share programs, so this shows no evidence that the Transformer is better rather than establishing that the random forest is. Both models misclassify 9 programs in most repeats, 6 of them the same programs.

### What the program-disjoint score relies on

[shortcut_analysis.py](../scripts/shortcut_analysis.py) uses the first repeat's folds and excludes `millisecond`. Of the remaining 32 columns, **11 take the same value in every row of every program** (`usage_counter`, `hiwater_rss`, `lock`, `signal_nvcsw`, `nr_ptes`, `task_size`, `vm_pgoff`, `policy`, `normal_prio`, `cgtime`, `cached_hole_size`) and carry no information.

| Feature | Program-level AUC strength | Depth-3 tree on this feature alone: row F1 | Programs correct | Random-forest permutation importance (F1 drop) |
| --- | ---: | ---: | ---: | ---: |
| `static_prio` | 0.766 | **0.884** | **88%** | 0.091 |
| `utime` | 0.702 | 0.542 | 63% | 0.034 |
| `free_area_cache` | 0.669 | 0.608 | 72% | 0.018 |
| `nvcsw` | 0.704 | 0.690 | 71% | 0.004 |
| `vm_truncate_count` | 0.708 | 0.669 | 66% | -0.007 |

Rows are the four most important features for the random forest plus `vm_truncate_count`, the next most separable column. AUC strength is max(AUC, 1 − AUC) of the per-program median against the label, computed without training. Full table: `runs/shortcut/features.csv`.

**A single column reproduces the program-disjoint result.** A three-level decision tree using only `static_prio` reaches 0.884 F1 and classifies 88% of unseen programs correctly, about the same as the full Transformer. The column is not a scheduling priority, despite its name: Linux static priorities lie between 100 and 139, whereas these values range from 13,988 to 31,855 and never decrease within a program (true for all 50 malware and 48 of 50 benign programs), which is the behaviour of a counter. Its class separation comes from the malware programs clustering on almost identical values (36 programs have medians between 13,988 and 15,521, and 14 between 22,182 and 23,231, including four programs at 22,191 and four at 22,225), while benign programs are spread from 14,118 to 30,945. Column names in this dataset appear unreliable in general: `prio`, for example, holds address-like values around 3.07 × 10⁹. This analysis cannot determine what the column measures or whether its separation reflects program behaviour or the way the malware and benign samples were collected.

Shared values do not indicate duplicated programs. No program has even 1% of its rows within distance 0.01 of another program's rows, although malware programs are more similar to one another than benign programs are (median distance to the nearest other-program row 0.20 against 0.33).

| Random forest, grouped CV (repeat 0) | Row F1 | Programs correct |
| --- | ---: | ---: |
| All 32 non-time features | 0.893 | 90% |
| Without `static_prio` | 0.861 | 88% |
| Without the top 2 (`+ utime`) | 0.820 | 85% |
| Without the top 3 (`+ free_area_cache`) | 0.807 | 83% |
| Without the top 5 (`+ nvcsw`, `min_flt`) | 0.745 | 75% |
| Without the top 8 or 12 | 0.765–0.771 | 78% |

Features were removed in order of permutation importance. Removing `static_prio` alone costs only 3 points because the forest compensates with other columns, but after the top five are removed performance falls to the level of 1-NN lookup and does not fall further: the next columns in the ranking have little or no importance, and several are constant.

**Summary of the grouped analysis.** With every program tested once, about 0.87–0.90 row F1 and 87–91% program accuracy survive program-disjoint evaluation, with wide intervals because there are only 100 programs. A default random forest is at least as good as the Transformer. Much of that performance is available from one column of uncertain meaning whose class separation rests on malware programs sharing nearly identical values; without the five most useful columns, a random forest falls to about 0.75–0.77 F1. Whether those columns describe malicious behaviour or collection conditions cannot be settled from this dataset, which is a reason to test on the larger, better-documented Android dataset.

```bash
python scripts/grouped_cv.py splits --repeats 3 --output runs/grouped_cv
python scripts/grouped_cv.py run --root runs/grouped_cv --models rf knn transformer
python scripts/grouped_cv.py summarize --root runs/grouped_cv --models transformer rf knn
python scripts/shortcut_analysis.py --root runs/grouped_cv --output runs/shortcut
```

### What the columns contain

Linux keeps `prio`, `static_prio` and `normal_prio` between 100 and 139 (120 by default), and they do not drift on their own. [column_audit.py](../scripts/column_audit.py) checks how every column actually behaves; it trains nothing. Full table: `runs/column_audit/columns.csv`.

**The header does not describe the values.**
- `static_prio` ranges from 13,988 to 31,855 and only steps upward within a program (98 of 100 programs), which is how a counter behaves (Figure 6).
- The genuine priority values 112, 114 and 120 (nice −8, −6 and 0) appear only in `shared_vm`, `end_data` and `maj_flt`, which are identical to one another in every row. They are plausibly the real `prio`/`static_prio`/`normal_prio`, but they are not adjacent in the header, so no constant shift of column names explains the data.
- `lock` is exactly `0xBF000000` in every row, which is `TASK_SIZE` on a 32-bit ARM kernel with the default 3G/1G split. The column named `task_size` is always 0.
- `prio` holds page-aligned values from `0xB6F02000` to `0xB6FFE000`, typical of user-space memory-map addresses on 32-bit ARM, and is constant within each program.
- Two groups of columns are identical row for row: the 11 constant columns, and `shared_vm` = `end_data` = `maj_flt`.
- Together these suggest the data came from a 32-bit ARM (Android) kernel. The column names cannot be used to interpret features.

**The strongest columns behave like recording-order counters.**
- Across programs, the first values of `static_prio`, `nvcsw`, `vm_truncate_count`, `map_count`, `exec_vm` and `utime` rise together, with Spearman correlation 0.65–0.89 against `static_prio` (Figure 7). Columns with different meanings would not move in lockstep across unrelated programs. Counters that keep growing while programs are recorded one after another would.
- Sorted by first `static_prio` value, the 100 programs' labels form **18 runs**. Random orders of 50 + 50 labels average 51 runs; the fewest in 20,000 random permutations was 33 (p < 0.0001).
- The 15 programs with the lowest values are all malware. Malware also forms a tight block at 20,853–22,281, where 13 of the 14 programs are malware.
- The priority value 112 occurs in 10 malware programs and no benign program.
- This pattern fits malware and benign samples recorded in separate batches, with the classifier partly learning when a sample was recorded. Without collection logs it remains a strong indication, not a proof.

![static_prio over time, by class](figures/leakage/figure_6_static_prio_over_time.png)

![First static_prio against first nvcsw, by class](figures/leakage/figure_7_counter_columns.png)

**Grouped CV without `static_prio` and the 11 constant columns** (20 features, same 15 folds as above):

| Model | Pooled row F1 (all 32 → 20 features) | Row F1 95% interval (20) | Programs correct (32 → 20) | Programs-correct 95% interval (20) | Folds where F1 fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformer (PyTorch) | 0.866 → 0.837 | 0.746–0.887 | 87.3% → 83.3% | 75–90% | 9 of 15 |
| Random forest | 0.903 → 0.871 | 0.767–0.909 | 91.0% → 88.3% | 78–91% | 12 of 15 |
| 1-NN (lookup only) | 0.772 → 0.737 | 0.664–0.826 | 80.0% → 74.3% | 68–84% | 14 of 15 |

- F1 falls by about 3 points for every model, not a large drop. The constant columns carry nothing, so the loss comes from `static_prio`.
- The random forest still beats the Transformer, in 10 of 15 folds (+0.030 mean paired F1).
- The small drop does not show that the remaining signal is behavioural. Removing `static_prio` leaves the other counter-like columns, which carry the same recording-order information. Testing that requires removing the whole correlated group.

**Grouped CV without the whole counter group.** Starting from the 20 features above, also drop the five other columns whose first values rise with `static_prio` (`nvcsw`, `utime`, `vm_truncate_count`, `map_count`, `exec_vm`). This leaves 15 features plus `millisecond`, on the same 15 folds.

| Model | Pooled row F1 (32 → 20 → 15) | Row F1 95% interval (15) | Programs correct (32 → 20 → 15) | Programs-correct 95% interval (15) | Per-fold F1 range (15) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformer (PyTorch) | 0.866 → 0.837 → **0.671** | 0.596–0.778 | 87% → 83% → **69%** | 60–78% | 0.38–0.76 |
| Random forest | 0.903 → 0.871 → **0.727** | 0.609–0.800 | 91% → 88% → **76%** | 66–83% | 0.65–0.86 |
| 1-NN (lookup only) | 0.772 → 0.737 → **0.644** | 0.540–0.723 | 80% → 74% → **70%** | 64–81% | 0.37–0.73 |

- Removing the counter group costs far more than removing `static_prio` alone: 14 F1 points for the random forest and 17 for the Transformer. F1 fell in all 15 folds for every model.
- About 69–76% of unseen programs are still classified correctly, above the 50% of guessing, with wide intervals.
- The random forest beats the Transformer in 12 of 15 folds (+0.062 mean paired F1). The gap widens once the counters are gone.
- Interpretation: most of the program-disjoint score depends on columns that behave like recording-order counters. The columns may also reflect real activity, so this shows the score cannot be separated from recording order, not that it is purely an artefact.
- Control (2026-12-02, `scripts/random_column_control.py`, RF, same folds): 200 random drops of 6 of the 19 informative units give median F1 0.887 (minimum 0.765) and median 89.3% of programs (minimum 77%). The counter group (0.727, 76%) is below every draw. Dropping the priority unit (`shared_vm`/`end_data`/`maj_flt`) alone gives 0.880 / 88%, mid-distribution.
- The remaining features still include `shared_vm`/`end_data`/`maj_flt`, whose value 112 occurs only in malware, so some batch information may survive.

```bash
python scripts/column_audit.py --output runs/column_audit --figures docs/figures/leakage
python scripts/grouped_cv.py run --root runs/grouped_cv_clean --splits runs/grouped_cv/splits \
    --models rf knn transformer --drop-features static_prio usage_counter normal_prio policy \
    vm_pgoff task_size cached_hole_size hiwater_rss nr_ptes cgtime signal_nvcsw lock
python scripts/grouped_cv.py summarize --root runs/grouped_cv_clean --models transformer rf knn
python scripts/grouped_cv.py run --root runs/grouped_cv_no_counters --splits runs/grouped_cv/splits \
    --models rf knn transformer --drop-features static_prio usage_counter normal_prio policy \
    vm_pgoff task_size cached_hole_size hiwater_rss nr_ptes cgtime signal_nvcsw lock \
    nvcsw utime vm_truncate_count map_count exec_vm
python scripts/grouped_cv.py summarize --root runs/grouped_cv_no_counters --models transformer rf knn
```

## Sources and verification

- **Original paper:** Ananbeh, O., and Alnozami, W. (2026). *Transformer-based deep learning framework for malware detection in Linux environments using structured process-level features*. *Journal of Computer Virology and Hacking Techniques*, 22, article 45. DOI: `10.1007/s11416-026-00629-w`. Local source: [AnchorPaper.pdf](../papers/AnchorPaper.pdf), Sections 3–4, Tables 3–5, and Section 6. Tables 4–5 were checked against the rendered PDF page.
- **Completed experiments:** [row-split runs](../runpod-results/runs/paper_row_five/) and [hash-split runs](../runpod-results/runs/paper_hash_five/), five seeds each. The separate `paper_row_trial` directory is a preliminary trial and is excluded from these summaries. PyTorch replication: [row-split runs](../runpod-results/runs/torch_row_five/) and [hash-split runs](../runpod-results/runs/torch_hash_five/); `torch_row_trial` is a one-epoch pipeline check and is likewise excluded.
- **Implementation:** [paper-style TensorFlow model](../malware_detection/tensorflow/paper_model.py) and [TensorFlow training pipeline](../malware_detection/tensorflow/train.py). The released-notebook comparison is documented in the [model guide](MODEL_GUIDE.md), which identifies the reviewed upstream revision.
- **Audit:** [summarize_reproduction.py](../scripts/summarize_reproduction.py) recomputes both classes' precision, recall, F1, accuracy, and confusion matrices directly from all ten `predictions.csv` files; checks them against saved metrics and experiment summaries; verifies source rows, hashes, labels, the 0.5 threshold, partition coverage, class balance, and cross-partition identifier overlap; and inspects dataset completeness and training histories. It requires only the Python standard library and does not retrain models. It currently covers the TensorFlow runs only. The PyTorch runs were checked separately: the metrics above were recomputed from all ten PyTorch `predictions.csv` files and match the saved metrics; every PyTorch `split.csv` is byte-identical to the TensorFlow file for the same split and seed; test-record order matches; hash-split partitions share no identifiers; and every run records the audited dataset SHA-256 and CUDA execution.

Reproduce the audit from the repository root:

```bash
python3 scripts/summarize_reproduction.py
```

The audited input CSV has SHA-256 `4097e02cb1cd117d3b11057b5eed3050c4f31a842ed3ccb99a0cbb19bfb6dccb`. All ten prediction files contain exactly the 20,000 test records specified by their saved splits, and all recomputed metrics agree with the saved artifacts.
