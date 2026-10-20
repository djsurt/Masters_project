# AnchorPaper reproduction results

This study reproduced the Transformer classifier described by Ananbeh and Alnozami in *Transformer-based deep learning framework for malware detection in Linux environments using structured process-level features* (2026). The reproduced model achieved a mean malware F1-score of **0.999850 ± 0.000128** under a stratified row split, consistent with the paper's finding of near-perfect performance on held-out records. However, when all observations belonging to each sample identifier were kept together, mean F1 fell to **0.876017 ± 0.042007**. This 12.383-percentage-point difference shows that the evaluation split materially changes the conclusion about generalization to previously unseen samples.

The main measured results below come from ten completed **TensorFlow** runs saved in this repository. A PyTorch port of the same architecture was then trained on the identical partitions as a cross-framework check; its ten runs are reported in a [separate section](#pytorch-replication) and lead to the same conclusions. The paper's five baseline models are included as published reference results; no newly trained baseline results are claimed here.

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

The hash split still evaluates only 20 held-out identifiers per run, with many correlated records per identifier. Repeated splits can reuse identifiers across runs, and the seed affects both initialization and partition membership. Consequently, the reported standard deviations describe variation across these five runs, rather than uncertainty from five independently collected datasets. No significance test against the paper's aggregate results is justified by these artifacts. Hash-held-out performance measures new identities within this one dataset; it does not establish generalization to new collection environments, malware families, future threats, or deployment prevalence. The source paper also acknowledges incomplete documentation of the collection environment and label verification. No external-dataset evaluation, architectural ablation, or matched baseline comparison is included in the measured results above.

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
