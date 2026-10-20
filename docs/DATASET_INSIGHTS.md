# What the dataset taught us

Reproducing the Transformer from [AnchorPaper](../papers/AnchorPaper.pdf) on the Kaggle malware dataset (`data/Malware dataset.csv`) showed that the dataset's structure matters more than the model. Full numbers are in [REPRODUCTION_RESULTS.md](REPRODUCTION_RESULTS.md); the structural audit is in [the temporal analysis notebook](../notebooks/kaggle_malware_temporal_analysis.ipynb).

## 1. 100,000 rows, but only 100 samples

The file looks large and clean: 100,000 records, balanced 50/50, with no missing values and no exact duplicates. In fact it comes from only **100 sample identifiers** in the `hash` column, 50 malware and 50 benign. Each identifier contributes exactly 1,000 rows. Some identifiers are APK filenames rather than cryptographic hashes.

## 2. Each sample is a time series

For every identifier, `millisecond` runs from 0 to 999 with one row per tick and no gaps. Each identifier keeps a single label throughout. The rows are therefore repeated snapshots of the same process over time, not independent observations. Many snapshots repeat: excluding `millisecond`, an identifier has a median of about 240 distinct feature vectors, with a range of 1 to 971. In 5 identifiers (3 malware, 2 benign), no feature other than `millisecond` ever changes.

## 3. Fewer useful features than it appears

Of the 32 process features (excluding `millisecond`), 11 hold the same value in every row, so they carry no information: `usage_counter`, `normal_prio`, `policy`, `vm_pgoff`, `task_size`, `cached_hole_size`, `hiwater_rss`, `nr_ptes`, `lock`, `cgtime` and `signal_nvcsw`. The features that vary most across samples are memory and scheduling counters, such as `reserved_vm`, `min_flt`, `total_vm` and `map_count`.

## 4. How the split is made decides the result

| Split | What the test set contains | Mean malware F1 (5 seeds) |
| --- | --- | ---: |
| Random row split (as in the paper) | New rows from all 100 identifiers already seen in training | 0.9999 ± 0.0001 |
| Hash-grouped split | 20 identifiers never seen in training or validation | 0.876 ± 0.042 |

A random row split puts snapshots of the same identifier in both the training and test sets. The model only has to recognise samples it has already seen, which gives near-perfect scores and reproduces the paper's claim. Holding out whole identifiers lowers F1 by about 12 percentage points. It also makes results much less stable across seeds, with F1 ranging from 0.83 to 0.93 and between about 1,500 and 3,700 errors per run.

## Takeaways

- **Check the unit of independence before splitting.** In this dataset, the independent unit is the identifier, not the row. Record-level splits overstate how well the model generalises to unseen software.
- **The near-perfect results in the paper are likely optimistic.** They measure recognition of known samples more than detection of new ones. Our experiments show this link with the split strategy but do not prove a specific memorisation mechanism.
- **The effective sample size is small.** A grouped test set has only 20 identifiers, which explains the high variance across seeds. Stronger claims would need more identifiers, a sample-level decision rule that aggregates the 1,000 predictions per identifier, or evaluation on an external dataset.
- **Count the informative features, not the columns.** About a third of the features are constant, and `millisecond` is a time index rather than a process property.
