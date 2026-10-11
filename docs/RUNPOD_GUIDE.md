# Paper-style malware Transformer on RunPod

This experiment interprets the architecture described in `papers/AnchorPaper.pdf`.
It is **not an exact reproduction**: the paper does not fully specify how a
33-feature row becomes a token sequence or the width of each attention head.
We make each scalar feature one token, project it to width 32, add fixed
sinusoidal feature-position codes, and use two 8-head encoders with head width
4, a two-layer width-32 feed-forward network, and dropout 0.2. Each row gets a
sigmoid malware score. `malware_detection/tensorflow/paper_model.py` contains this model; the pre-existing
`malware_detection/tensorflow/model.py` remains the authors' released one-token architecture.

## Before deploying

The local CSV has 100,000 complete, non-duplicate rows. The paper says 505
records were removed, leaving 99,495. The cause of that mismatch is unresolved,
so scores cannot be claimed as an exact match to the paper. The paper's row
split lets observations from the same `hash` appear in both train and test.
Use `--split row` for a close comparison and `--split hash` to estimate
performance on held-out sample identifiers. Both use a separate validation
set and fit Min-Max scaling on training rows only.

Build a fresh organized archive before uploading:

```bash
python scripts/build_tensorflow_bundle.py
```

The generated `artifacts/bundles/runpod-paper-reproduction.tar.gz` contains the code, tests,
requirements, and dataset. No PDF, virtual environment, or old runs are needed
on the Pod.

## Pod configuration

Create one GPU Pod (not a Serverless endpoint):

- GPU: one RTX A5000 (24 GB) is ample for this small model. Check the
  current total rate before deploying; the listed Secure Cloud GPU rate is
  $0.27/hour, before storage.
- Container: the official `tensorflow/tensorflow:2.21.0-gpu-jupyter` image is
  convenient, but an existing Linux GPU Pod also works after installing
  TensorFlow with CUDA support as shown below.
- Storage: at least 20 GB container disk and a persistent `/workspace` volume
  for experiment outputs. Expose the Jupyter port 8888 if the Pod interface
  does not do so automatically.
- Set a Pod stop/terminate limit in RunPod to cap idle spending. Save or
  download `/workspace/paper-reproduction/runs/` before terminating a Pod
  unless a persistent volume is attached.

Transfer the archive with `runpodctl` or Jupyter. `runpodctl` is already
installed on this Mac and is provided in RunPod Pods. In a **Mac terminal**:

```bash
cd /Users/dhananjaysurti/Masters_project
runpodctl send artifacts/bundles/runpod-paper-reproduction.tar.gz
```

Keep that command running and copy the one-time code it prints. In the
**Pod terminal**, run `cd /workspace` and `runpodctl receive CODE`, replacing
`CODE` with the printed code. Wait for both commands to finish, then check
`ls -lh /workspace/runpod-paper-reproduction.tar.gz`.

Alternatively, use the Jupyter file browser to upload the archive to
`/workspace`. Once the archive is there, run:

```bash
cd /workspace
tar --no-same-owner --no-same-permissions --touch -xzf runpod-paper-reproduction.tar.gz
cd paper-reproduction
# Only if `python -c 'import tensorflow'` reports ModuleNotFoundError:
python -m pip install 'tensorflow[and-cuda]==2.21.0'
python -m pip install -r requirements/tensorflow-runpod.txt
python -c 'import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices("GPU"))'
python -m unittest discover -s tests/tensorflow -t . -v
```

The GPU check must show a GPU before training. Run a one-epoch trial to measure
the Pod's speed and confirm that metrics and checkpoints are saved:

```bash
python -m malware_detection.tensorflow.train --architecture paper --split row --require-gpu \
  --epochs 1 --seed 42 --output runs/paper_row_trial
```

The trial score is not a final result. Inspect its `metrics.json`, `history.csv`,
and `split.csv`. Use the elapsed time for one epoch to estimate the cost of five
runs, allowing for setup, evaluation, and early stopping. Only if the estimate
fits the budget, run five independent seeds for a mean and standard deviation:

```bash
python -m malware_detection.tensorflow.experiments --split row --output-root runs/paper_row_five
```

The five-run summary is `runs/paper_row_five/summary.json`. For a second,
more stringent evaluation on unseen sample identifiers:

```bash
python -m malware_detection.tensorflow.experiments --split hash --output-root runs/paper_hash_five
```

Each run saves the model, preprocessing scaler, split assignments, training
history, predictions, and confusion matrix. The runner refuses to train if
TensorFlow cannot see a GPU. Use a fresh output path for each invocation.
