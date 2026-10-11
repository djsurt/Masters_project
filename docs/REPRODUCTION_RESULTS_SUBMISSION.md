# Reproduction results: Transformer-based malware detection

This study reproduced the Transformer classifier described by Ananbeh and Alnozami in *Transformer-based deep learning framework for malware detection in Linux environments using structured process-level features* (2026). The reproduced model achieved a mean malware F1-score of **0.999850 ± 0.000128** under a stratified row split, consistent with the paper's finding of near-perfect performance on held-out records. However, when all observations belonging to each sample identifier were kept together, mean F1 fell to **0.876017 ± 0.042007**. This 12.383-percentage-point difference shows that the evaluation split materially changes the conclusion about generalization to previously unseen samples.

The measured results below come from ten completed **TensorFlow** experiments conducted for this reproduction. The paper's five baseline models are included as published reference results; no newly trained baseline or PyTorch Transformer benchmark results are claimed here.

## Dataset and experimental method

The Kaggle malware dataset used in this reproduction contains 100,000 records: 50,000 malware and 50,000 benign. An audit found no duplicate records, missing values, or non-finite numeric predictors. The dataset contains 100 distinct values of the `hash` identifier, with 50 identifiers per class and exactly 1,000 records per identifier. Each identifier has one consistent label. Some identifiers are APK filenames, so “hash” here refers to the dataset's sample-identifier column rather than a guarantee that every value is a cryptographic hash.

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

The following table preserves the values printed in the original paper's Tables 4 and 5 (PDF page 15). Published precision, recall, and accuracy come from Table 4; published F1 means and standard deviations come from Table 5. Reproduction values are arithmetic means across five runs, with **sample standard deviations** for F1 (`ddof=1`). The paper does not identify its standard-deviation convention. Malware is the positive class for all precision, recall, and F1 values computed in this reproduction.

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

## Interpretation and limitations

The reproduction supports the original paper's central observation that a small Transformer can classify held-out records from this dataset with near-perfect performance. It also shows that this result is sensitive to how records are partitioned. Keeping identities together lowers mean F1 by 12.383 percentage points and increases variation across seeds. An audit of the recorded partition assignments confirms that row-split test observations share sample identities with training observations even though the identifier itself is excluded from the predictors. Correlated observations and sample-specific feature patterns can therefore make row-level performance optimistic for the task of detecting previously unseen samples. These experiments show the association with split strategy; they do not isolate a particular memorization mechanism.

Several factors prevent claiming an exact replication. The paper reports removing 505 records and evaluating 19,899 test records after cleaning, whereas the dataset used in this reproduction retains all 100,000 complete, distinct records. The paper discusses correlation filtering, importance-based selection, and outlier treatment without fully specifying a reproducible final procedure; this implementation uses all 33 predictors. Tokenization and per-head width are explicit architectural choices made for this reproduction. Framework versions, hardware, exact partitions, and possibly preprocessing therefore differ. The separate validation subset follows the paper's Section 3.8; it differs from the authors' released notebook, which uses its test partition during validation. In this reproduction, preprocessing is fitted only on training observations.

The hash split still evaluates only 20 held-out identifiers per run, with many correlated records per identifier. Repeated splits can reuse identifiers across runs, and the seed affects both initialization and partition membership. Consequently, the reported standard deviations describe variation across these five runs, rather than uncertainty from five independently collected datasets. No significance test against the paper's aggregate results is justified by the available experimental evidence. Hash-held-out performance measures new identities within this one dataset; it does not establish generalization to new collection environments, malware families, future threats, or deployment prevalence. The source paper also acknowledges incomplete documentation of the collection environment and label verification. No external-dataset evaluation, architectural ablation, or matched baseline comparison is included in the measured results above.

## Implementation and verification work

The work completed for this reproduction comprised a TensorFlow implementation of the paper-style feature-token Transformer, a training and evaluation pipeline, two stratified partitioning strategies, and an independent audit of the resulting predictions. Five experiments were completed for each strategy, giving ten evaluated runs. A preliminary trial was excluded from the reported statistics. The implementation and evaluation choices are described in the experimental method above so that the results can be interpreted without access to the accompanying code.

For every run, the experiment recorded the configuration, original record assignments, training history, validation-selected model checkpoint, predicted malware probabilities, and test metrics. A separate audit recomputed precision, recall, F1, accuracy, and confusion matrices for both classes directly from the ten sets of test predictions. It checked these calculations against the recorded metrics and experiment summaries, matched predictions to their original records and labels, and verified the 0.5 decision threshold. Each run contained predictions for exactly the 20,000 records assigned to its test partition, and every recomputed metric agreed with the recorded result.

The audit also verified dataset completeness, partition coverage, class balance, the number of sample identifiers in each partition, and identifier overlap between partitions. It confirmed that every row-split run shared all 100 identifiers across training, validation, and testing, whereas every hash-split run had no identifier overlap between partitions. Training histories were inspected to establish the completed epoch counts and the epochs with the lowest validation loss. These checks support the numerical results and split comparison reported here; they do not require or imply additional model training.

The original paper's methodological description and numerical results were reviewed alongside the authors' released notebook. The published comparison values were transcribed from Tables 4 and 5 and checked against the rendered paper. Published baseline values remain reference results only: no matched baseline evaluation or PyTorch benchmark is included in the ten measured experiments.

## Reference

Ananbeh, O., and Alnozami, W. (2026). *Transformer-based deep learning framework for malware detection in Linux environments using structured process-level features*. *Journal of Computer Virology and Hacking Techniques*, 22, article 45. DOI: 10.1007/s11416-026-00629-w. Relevant material: Sections 3–4 and 6, Tables 3–5, and Figure 7; Tables 4–5 appear on PDF page 15.
