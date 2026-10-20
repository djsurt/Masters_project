# PyTorch baseline on RunPod

This ports **malware_detection/tensorflow/paper_model.py**, the feature-token architecture used in the ten
completed TensorFlow runs. It does not port the single-token malware_detection/tensorflow/model.py variant.
The TensorFlow architecture, training behavior, and saved results are preserved. Train new models from
scratch; the reference files supply partitions and comparison metrics, not weights.

## What matches

- 33 scalar feature tokens, shared linear projection to width 32, fixed sinusoidal
  feature positions, two encoder blocks, eight heads of width four.
- Attention output dropout 0.2, post-residual LayerNorm epsilon 1e-6, two linear
  feed-forward layers of width 32 with ReLU between them, feed-forward output
  dropout 0.2, flattening to 1,056 values, and a binary classifier.
- Adam learning rate 0.001, betas (0.9, 0.999), epsilon 1e-7; batch size 64;
  at most 20 epochs; best validation-loss checkpoint; patience three.
- Training-only Min-Max scaling, 64/16/20 partitions, threshold 0.5, per-row
  metrics, five seeds (42-46), mean and sample standard deviation of malware F1.

`forward()` returns logits. BCEWithLogitsLoss combines sigmoid and binary
cross-entropy; evaluation explicitly applies sigmoid. Attention weight dropout
is zero, matching the existing Keras MultiHeadAttention default; output dropout
is separate. These details are why the port uses an explicit encoder block.

PyTorch reference: [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention).

This is architectural and experimental equivalence, not identical training.
Framework random generators, attention initialization, Adam implementation details,
and floating-point kernels differ. Identical seed numbers do not imply identical
initial weights. GPU execution is not guaranteed bitwise deterministic. Neither
implementation uses mixed precision in this pipeline.

Local checks passed using PyTorch 2.14.1 on CPU: copied TensorFlow weights produce
matching probabilities (atol 2e-6, rtol 2e-5); all ten reference partitions and
training-only scaler extrema pass; a small end-to-end training/evaluation/checkpoint
test passes. Full CUDA runs (RTX 3090, PyTorch 2.8.0, CUDA 12.8) have since been
completed for both splits; results are in the PyTorch replication section of
[REPRODUCTION_RESULTS.md](REPRODUCTION_RESULTS.md).

## Reading order

1. `malware_detection/pytorch/model.py`: token projection, positions, attention, feed-forward layers,
   and logits. One CSV row is one example, not a temporal sequence.
2. `malware_detection/pytorch/data.py`: cleaning, splitting, saved-partition validation, scaling.
3. `malware_detection/pytorch/train.py`: training loop, validation selection, test evaluation, artifacts.
4. `malware_detection/pytorch/experiments.py`: repeated holdouts and summary statistics.

## Upload

The archive includes the CSV, PyTorch code and tests, and all ten TensorFlow
reference splits/configurations/metrics. It contains no TensorFlow dependency
or saved TensorFlow models. Rebuild it after modifying the source:

```bash
python scripts/build_torch_bundle.py
runpodctl send artifacts/bundles/runpod-torch-reproduction.tar.gz
```

Alternatively, upload `artifacts/bundles/runpod-torch-reproduction.tar.gz` through Jupyter.
Use a GPU Pod with a **CUDA-enabled PyTorch image and Python 3.11 or newer**.
The code requires torch >=2.6; local validation used 2.14.1. Keep the image's
CUDA-enabled torch installation. The commands below check it before training.
Use persistent storage at `/workspace` for results.

In the Pod terminal (replace CODE if using runpodctl):

```bash
cd /workspace
runpodctl receive CODE
tar --no-same-owner --no-same-permissions --touch -xzf runpod-torch-reproduction.tar.gz
cd torch-reproduction
python -m pip install -r requirements/pytorch.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
python -m unittest discover -s tests/pytorch -t . -v
```

Omit `runpodctl receive CODE` if you uploaded through Jupyter. Do not install
TensorFlow on the Pod. The optional local `tests/parity/test_forward_equivalence.py` is not included
in the archive because its purpose is cross-framework verification.

## One-epoch GPU trial

```bash
python -m malware_detection.pytorch.train --split row --seed 42 --epochs 1 --require-gpu \
  --split-file reference_splits/paper_row_five/seed_42/split.csv \
  --output runs/torch_row_trial
```

Check that `best.pt`, `metrics.json`, and `predictions.csv` are produced. This
trial is only a pipeline/speed check, not the final baseline. Use a new output
directory if repeating any command; existing results are never overwritten.

## Full baseline: five seeds for each split

```bash
python -m malware_detection.pytorch.experiments --split row \
  --reference-root reference_splits/paper_row_five \
  --output-root runs/torch_row_five

python -m malware_detection.pytorch.experiments --split hash \
  --reference-root reference_splits/paper_hash_five \
  --output-root runs/torch_hash_five
```

Both commands reuse the exact TensorFlow row assignments, including test order.
The runner checks reference seed/split metadata before launching. Scaling is
refitted on those same training rows. A standalone run can omit `--split-file`
to generate a new split, but use the reference files for this comparison.

On the original local project, reference roots are instead
`runpod-results/runs/paper_row_five` and `runpod-results/runs/paper_hash_five`.

Read each experiment's `summary.json`. TensorFlow comparison targets are:

| Split | Malware F1 mean +/- sample SD | Mean accuracy |
| --- | --- | --- |
| Row | 0.99984998 +/- 0.00012751 | 0.99985 |
| Hash | 0.87601725 +/- 0.04200666 | 0.87321 |

Measured PyTorch results on the same partitions: row 0.99993999 +/- 0.00013419
(accuracy 0.99994); hash 0.86193817 +/- 0.05468163 (accuracy 0.86113).

Row tests share sample identities with training. Hash tests hold out identities,
but still score individual observations, not one aggregate prediction per hash.
Five runs are repeated holdouts, not five-fold cross-validation. No baseline
models or architectural ablations are run by these commands.

Each seed saves `best.pt`, `preprocessing.pkl`, `config.json`, `environment.txt`,
`split.csv`, `history.csv`, `metrics.json`, and `predictions.csv`. Config records
the dataset SHA-256, software versions, device, and hyperparameters. Epoch indices
start at zero. `best.pt` contains model parameters/configuration and checkpoint
epoch/loss; it is an inference checkpoint, not an optimizer-resume checkpoint.

Download the full `runs/` directory before terminating the Pod. For example:

```bash
tar -czf torch-results.tar.gz runs
```

## Reload a checkpoint

```python
import pickle
import pandas as pd
import torch
from malware_detection.pytorch.model import PaperTransformer

run = "runs/torch_row_five/seed_42"
checkpoint = torch.load(f"{run}/best.pt", map_location="cpu", weights_only=True)
model = PaperTransformer(**checkpoint["model_config"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()
# Load preprocessing pickle only from your own trusted experiment artifacts.
with open(f"{run}/preprocessing.pkl", "rb") as stream:
    preprocessing = pickle.load(stream)
rows = pd.read_csv("data/Malware dataset.csv").head(5)
x = preprocessing["scaler"].transform(rows[preprocessing["feature_columns"]])
with torch.inference_mode():
    probabilities = model(torch.tensor(x, dtype=torch.float32)).sigmoid()
print(probabilities)
```
