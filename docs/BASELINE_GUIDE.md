# AnchorPaper comparison models

The five baselines in AnchorPaper Sections 3.9 and 4.2 are implemented under
`malware_detection/baselines/`. This workflow compares them using exactly the
same train, validation, and test rows as the completed TensorFlow Transformer
runs. Their full-dataset scores must be measured by running the commands below;
implementation checks are not benchmark results.

| CLI name | Model | Specification |
| --- | --- | --- |
| `rf` | Random Forest | 100 trees, Gini impurity, square-root feature sampling; scikit-learn classifier defaults corresponding to the paper's 0.24.2 release |
| `gb` | Gradient Boosting | 100 estimators, learning rate 0.1, depth 3, binary log loss |
| `svm` | Support Vector Machine | `SVC`, RBF kernel, C=1, gamma=`scale`, no probability calibration |
| `cnn` | 1D-CNN | Conv1D with 64 filters, then 32 filters, both kernel size 3; max pooling and a dense binary classifier |
| `lstm` | LSTM | One 64-unit LSTM, dropout 0.2, dense binary classifier |

The classical models use scikit-learn; CNN and LSTM use PyTorch and return
logits. Each example is one row of 33 scalar features in CSV order. The neural
models operate across those feature positions, not across timestamps or
different records belonging to a hash.

## Reproduction choices

The paper does not specify every CNN detail. This implementation uses ReLU
after each convolution, valid padding, stride 1, max pooling of width/stride 2,
flattening, and one linear output. It adds no CNN dropout or hidden dense layer.
The LSTM is unidirectional and passes the last hidden state through dropout and
one linear output. These choices complete the published architectural sketch;
they are not claimed to recover unavailable implementation details.

The paper describes the classical models as using scikit-learn 0.24.2 defaults.
The implementation makes their main hyperparameters explicit, using modern
equivalent names such as Random Forest `max_features="sqrt"` (formerly
classifier `"auto"`) and Gradient Boosting `loss="log_loss"` (formerly
`"deviance"`). The paper also calls SVM a linear method in its discussion;
the operational choice here follows its stated default configuration, which
is RBF `SVC`. Software versions, estimator parameters, and dataset SHA-256 are
recorded in each run. Numerical equivalence to old library versions is not
assumed.

The preprocessing and evaluation protocol matches the local Transformer:

- Drop missing and exact duplicate rows; exclude hash and class labels from inputs.
- Reuse saved source-row assignments and their order. Fit Min-Max scaling on
  training rows only, and transform validation/test rows with the same scaler.
- Fit every model on the training partition only. On this dataset the sizes
  are 64,000 training, 16,000 validation, and 20,000 test rows.
- For CNN/LSTM, use Adam at 0.001, batch size 64, at most 20 epochs,
  validation-loss early stopping with patience 3, and the best checkpoint.
- Report benign and malware metrics, macro/weighted averages, and a confusion
  matrix per row. Five runs use seeds 42-46; variability is sample standard
  deviation across repeated holdouts, not five-fold cross-validation.

Classical models leave validation rows unused so their training data matches
the neural models. They use no validation or test data for tuning and retain
the estimator's native `predict()` decision rule. In particular, a probability
tie in a tree classifier selects benign. Neural models classify malware at
probability >=0.5. SVM records
`malware_decision_score`, which is an uncalibrated decision margin, rather than a
malware probability. RF, GB, CNN, and LSTM record `malware_probability`.

An unseen-hash test evaluates new sample identities within this dataset.
The row-split test includes identities already observed during training.
Report the two protocols separately and do not compare a hash-held-out score
to the paper's row-split baseline as evidence of an architecture ranking.

## Local use

From the project root, use an environment containing PyTorch >=2.6 and install
the other dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements/baselines.txt
python -m unittest discover -s tests/baselines -t . -v
```

A single Random Forest experiment on the saved seed-42 hash split:

```bash
python -m malware_detection.baselines.train --model rf --split hash --seed 42 \
  --split-file runpod-results/runs/paper_hash_five/seed_42/split.csv \
  --output runs/baseline_rf_hash_42
```

A CNN experiment on the same split:

```bash
python -m malware_detection.baselines.train --model cnn --split hash --seed 42 \
  --split-file runpod-results/runs/paper_hash_five/seed_42/split.csv \
  --device auto --output runs/baseline_cnn_hash_42
```

For a quick pipeline trial, use `--epochs 1` with a neural model. This is still
a training run on the full supplied dataset, not a benchmark to report as the
final result. The automated tests use small fixtures to check all five models.
An output directory must be new; previous experiment artifacts are preserved.

## Five models, five seeds, both split protocols

```bash
python -m malware_detection.baselines.experiments --split row \
  --reference-root runpod-results/runs/paper_row_five \
  --output-root runs/baselines_row_five

python -m malware_detection.baselines.experiments --split hash \
  --reference-root runpod-results/runs/paper_hash_five \
  --output-root runs/baselines_hash_five
```

Each command runs all five models by default (25 fits per protocol). Select
models with `--models rf gb svm` or `--models cnn lstm`. `--device auto` uses
CUDA for neural models when available and CPU otherwise; classical models
always run on CPU. `--require-gpu` requires CUDA for the neural portion of a
mixed experiment. `--n-jobs` controls Random Forest parallelism. These commands
can take substantial time, especially an RBF SVM on all training rows.

The runner checks reference seed/split metadata and saved row assignments before
starting. It writes a separate directory for each model and seed, plus per-run
`results.json`/`results.csv` and aggregate `summary.json`/`summary.csv` files.
Published paper values are labeled separately from new measurements. When the
reference directory contains `metrics.json`, summaries also include the saved
Transformer scores and each baseline's F1 difference from the Transformer on
the same seed and split. Negative differences mean lower baseline F1. Missing
reference metrics remain explicitly unavailable. Use these local comparisons
to assess the models and the published values only as contextual reference.

## RunPod bundle

Build an archive containing code, dependencies, tests, the CSV, and all ten saved
reference split/config/metric sets:

```bash
python scripts/build_baseline_bundle.py
```

Upload `artifacts/bundles/runpod-baselines-reproduction.tar.gz` to a PyTorch GPU
Pod. From its terminal:

```bash
cd /workspace
tar --no-same-owner --no-same-permissions --touch -xzf runpod-baselines-reproduction.tar.gz
cd baselines-reproduction
python -m pip install -r requirements/baselines.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable"'
python -m unittest discover -s tests/baselines -t . -v

python -m malware_detection.baselines.experiments --split row --require-gpu \
  --reference-root reference_splits/paper_row_five \
  --output-root runs/baselines_row_five

python -m malware_detection.baselines.experiments --split hash --require-gpu \
  --reference-root reference_splits/paper_hash_five \
  --output-root runs/baselines_hash_five
```

Retain the Pod image's CUDA-enabled PyTorch installation. The baseline bundle
does not require TensorFlow. Download the results before terminating the Pod:

```bash
tar -czf baseline-results.tar.gz runs
```

## Saved artifacts

Each run records `config.json`, `environment.txt`, `preprocessing.pkl`,
`split.csv`, `metrics.json`, and `predictions.csv`. Classical runs save
`best.pkl`; neural runs save `best.pt` and `history.csv`. The confusion matrix
has true classes in rows and predicted classes in columns, ordered benign (0),
malware (1). Probability thresholds and SVM score semantics are recorded with
the metrics.

Neural checkpoints contain weights and model configuration. Reload one with:

```python
import torch
from malware_detection.baselines.models import build_neural_model

checkpoint = torch.load("runs/baseline_cnn_hash_42/best.pt",
                        map_location="cpu", weights_only=True)
model = build_neural_model("cnn", **checkpoint["model_config"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()
# Apply the saved scaler and feature order before passing rows to this model.
```

See [the measured Transformer comparison](REPRODUCTION_RESULTS.md) for the
completed results, and [the PyTorch Transformer guide](TORCH_RUNPOD_GUIDE.md)
to train the Transformer itself in the same framework.

## Sources

- [AnchorPaper](../papers/AnchorPaper.pdf), Sections 3.9 and 4.2, Tables 4-5.
- scikit-learn 0.24 documentation:
  [RandomForestClassifier](https://scikit-learn.org/0.24/modules/generated/sklearn.ensemble.RandomForestClassifier.html),
  [GradientBoostingClassifier](https://scikit-learn.org/0.24/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html),
  [SVC](https://scikit-learn.org/0.24/modules/generated/sklearn.svm.SVC.html).
