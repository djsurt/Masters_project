# Malware Transformer: implementation and first experiment

`malware_detection/tensorflow/model.py` defines the model. `malware_detection/tensorflow/train.py` loads your CSV, trains it,
and saves the result. You can also import `build_model()` into a notebook.

## What this reproduces

Reference: Ananbeh and Alnozami, *Transformer-based deep learning framework for
malware detection in Linux environments using structured process-level features*,
DOI: https://doi.org/10.1007/s11416-026-00629-w.

The paper and its released code disagree. This implementation follows the
**released notebook's architecture**, checked at commit
`416bd90fb9a75586bd755e22d7579c92456dbd32`:
https://github.com/oananbeh/Malware-Detection/blob/416bd90fb9a75586bd755e22d7579c92456dbd32/src/Malware%20Detection.ipynb

| Detail | Paper | Released code and our default model |
| --- | --- | --- |
| Input | 33 numeric features | 33 numeric features |
| Embedding | Width 32; reshape unspecified | Dense(32, ReLU), reshape to one token |
| Encoders / attention heads | 2 / 8 | 2 / 8 |
| Width of each attention head | Not explicit | `key_dim=32` for each of 8 heads |
| Positional encoding | Sinusoidal in Algorithm 1 | Absent |
| Feed-forward sublayer | Two linear layers with ReLU between | One Dense(32, ReLU) |
| Dropout | 0.2 | 0.1 |
| Output | Flatten, sigmoid classifier | Flatten, sigmoid classifier |

Earlier advice in our conversation proposed one token per feature and
`key_dim=4`. That is a possible interpretation of the prose, but **it is not
the authors' released implementation**. The code here supersedes that sketch.
Passing `--dropout 0.2` changes only dropout; it does not resolve the other
differences or constitute an exact reproduction of the paper.

## Read malware_detection/tensorflow/model.py in this order

1. **`build_model()` receives a row of 33 scaled numbers.** `hash` identifies
   the sample and `classification` is the answer, so neither goes into the
   network. `millisecond` remains an input, matching the 33-column setup.
2. **`input_projection` learns 32 combinations of those numbers.** A Dense
   layer computes weighted sums plus biases; ReLU replaces negative outputs
   with zero. Its output is a learned representation of the whole record.
3. **`single_token` adds the sequence axis.** A batch changes from
   `(batch, 32)` to `(batch, 1, 32)`. There is one token per record, not 33
   feature tokens and not a sequence of 1,000 timestamps.
4. **`encoder_block()` runs twice.** Each block applies self-attention, adds
   its input back (a residual connection), and normalizes it. A Dense/ReLU
   layer then transforms that result, dropout randomly masks some activations
   during training, and another residual addition and normalization follow.
   Dropout is disabled during prediction.
5. **`malware_probability` produces one number between zero and one.** The
   training script encodes benign as 0 and malware as 1. A probability of 0.8
   becomes a malware prediction at the fixed 0.5 decision threshold. The
   probability is a model estimate, not a guarantee of calibration.
6. **`compile()` sets the learning rule.** Binary cross-entropy penalizes
   incorrect probabilities; Adam updates weights using its gradients.
   Compilation builds the training configuration; `fit()` performs training.

```text
33 numeric features from one CSV row
          |
     Dense(32, ReLU)          -> (batch, 32)
          |
     Reshape to one token    -> (batch, 1, 32)
          |
     Encoder block 1         -> (batch, 1, 32)
          |
     Encoder block 2         -> (batch, 1, 32)
          |
     Flatten                -> (batch, 32)
          |
     Dense(1, sigmoid)       -> (batch, 1)
```

**Single-token limitation:** each attention head has just one key to attend to.
Its attention softmax is therefore `[1]` for every input. The learned value
and output projections still transform the representation, but attention
cannot compare separate feature tokens or timestamps. The Dense layers can
still learn relationships between input features. This is a limitation of the
released architecture, and is why its presence of an attention layer alone
does not establish the paper's claimed feature-to-feature attention behavior.

## Training and data splitting

The trainer drops missing and exact duplicate rows, validates labels, and
uses all 33 numeric inputs without extra feature selection. The paper's final
model specifies 33 inputs despite discussing feature selection elsewhere.

Your data has 100 sample identifiers, each with 1,000 observations. By default,
the trainer stratifies identifiers by label and assigns 64 identifiers to
training, 16 to validation, and 20 to testing. Every observation of a sample
stays in its assigned partition. On your current CSV, that gives
64,000 / 16,000 / 20,000 rows, with balanced classes in each partition.

Min-Max scaling is fitted on training rows only and reused for validation and
test rows. Held-out values can legitimately fall outside [0, 1]. Early stopping
monitors validation loss with patience 3; the best validation checkpoint is
evaluated once on the test set. Defaults are batch size 64, up to 20 epochs,
Adam learning rate 0.001, and seed 42. A seed controls random initialization
and splits; it does not guarantee bitwise equality on every platform.

These are deliberate evaluation improvements over the released notebook,
which scales before splitting and passes its test set as validation data.
Consequently, this is an architecture reproduction with a revised evaluation
protocol; you should not expect the paper's reported scores. `--split row`
provides a row-wise comparison while retaining training-only scaling and
separate validation; it allows sample identities to overlap across partitions.
Metrics are per row, even under the hash split. Related rows are not 100,000
independent executables. This script runs one experiment, not the paper's
five-run statistical evaluation or ablation study.

## Commands

From this project directory:

```bash
source .venv/bin/activate

# Inspect the architecture without training.
python -m malware_detection.tensorflow.model

# Run a complete experiment with the safe default split.
python -m malware_detection.tensorflow.train

# Optional: try a single epoch first.
python -m malware_detection.tensorflow.train --epochs 1

# Optional: compare a row split in a separate run.
python -m malware_detection.tensorflow.train --split row

# Run implementation checks (not a full training experiment).
python -m unittest discover -s tests/tensorflow -t . -v
```

Each training invocation creates a new timestamped directory under `runs/`:

- `best.keras`: full model and weights selected using validation loss.
- `preprocessing.pkl`: training-fitted scaler and ordered feature names.
- `config.json` and `split.csv`: settings and original CSV row assignments.
- `history.csv`: training and validation metrics per epoch.
- `metrics.json`: classification report and confusion matrix; matrix rows
  are true classes and columns are predicted classes, ordered benign, malware.
- `predictions.csv`: held-out row identifiers, true labels, probabilities,
  and thresholded predictions.

An explicit `--output path` must name a directory that does not already exist,
so earlier experiments are not overwritten.

To use the same model from a notebook:

```python
from malware_detection.tensorflow.model import build_model
from malware_detection.tensorflow.train import prepare_data

parts, scaler, feature_names = prepare_data("data/Malware dataset.csv")
model = build_model(num_features=len(feature_names))
model.summary()
```

To predict with a saved experiment (load pickle files only from trusted runs):

```python
import pickle
import pandas as pd
from tensorflow import keras
from malware_detection.tensorflow.paper_model import SinusoidalPositionEncoding

# Importing the custom layer registers it when loading paper-style checkpoints.

run = "runs/YOUR_RUN_DIRECTORY"
model = keras.models.load_model(f"{run}/best.keras")
with open(f"{run}/preprocessing.pkl", "rb") as stream:
    preprocessing = pickle.load(stream)
rows = pd.read_csv("data/Malware dataset.csv").head(5)
x = preprocessing["scaler"].transform(rows[preprocessing["feature_columns"]])
probabilities = model.predict(x, verbose=0).ravel()
print(probabilities)
```
