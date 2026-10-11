# Linux malware detection

TensorFlow and PyTorch implementations of the feature-token Transformer described
in the anchor paper. TensorFlow also includes the authors' released single-token
architecture. Run the commands below from this project directory.

The five comparison models from the paper are also implemented: Random Forest,
Gradient Boosting, SVM, 1D-CNN, and LSTM. The saved Transformer results and paper
comparison are in [the results report](docs/REPRODUCTION_RESULTS.md).

## Layout

```text
malware_detection/
  baselines/
    models.py            # Random Forest, Gradient Boosting, SVM; model registry
    neural.py            # PyTorch 1D-CNN and LSTM
    train.py             # Train one baseline and save evaluation artifacts
    experiments.py       # Paired multi-model, multi-seed comparison
  tensorflow/
    model.py             # Authors' released single-token architecture
    paper_model.py       # Paper-style feature-token architecture
    train.py             # Preprocessing, training, and evaluation
    experiments.py       # Five-seed experiment runner
  pytorch/
    model.py             # Feature-token model returning logits
    data.py              # Preprocessing and saved-split reuse
    train.py             # Training loop, evaluation, and checkpoints
    experiments.py       # Five-seed runner paired with TensorFlow splits
tests/
  baselines/             # All five models, CLI, saved splits, and checkpoints
  tensorflow/            # TensorFlow model and data checks
  pytorch/               # PyTorch pipeline and checkpoint checks
  parity/                # Cross-framework forward equivalence
scripts/                 # RunPod bundle builders
requirements/            # Dependencies for each framework
docs/                    # Model guides, RunPod instructions, and results
data/                    # CSV and original dataset archive
papers/                  # AnchorPaper.pdf
notebooks/               # Dataset exploration
artifacts/bundles/       # Current RunPod archives; originals in legacy/
runpod-results/          # Preserved TensorFlow experiment artifacts
model-visualization/     # Annotated static architecture page
```

## TensorFlow

```bash
source .venv/bin/activate
python -m pip install -r requirements/tensorflow.txt
python -m malware_detection.tensorflow.model
python -m malware_detection.tensorflow.train --architecture paper --split hash
python -m unittest discover -s tests/tensorflow -t . -v
```

Omit `--architecture paper` to train the released single-token model. Training
uses `data/Malware dataset.csv` by default and writes a fresh directory under `runs/`.

```python
from malware_detection.tensorflow.paper_model import build_paper_model
from malware_detection.tensorflow.train import prepare_data

parts, scaler, features = prepare_data("data/Malware dataset.csv")
model = build_paper_model(num_features=len(features))
```

## PyTorch

Use a PyTorch environment with `torch >= 2.6`; on RunPod retain the image's
CUDA-enabled installation. The PyTorch package does not import TensorFlow.

```bash
python -m pip install -r requirements/pytorch.txt
python -m malware_detection.pytorch.train --split hash --output runs/torch_hash
python -m unittest discover -s tests/pytorch -t . -v
```

```python
from malware_detection.pytorch.model import PaperTransformer
from malware_detection.pytorch.data import prepare_data
```

Both experiment runners require a GPU. For a paired PyTorch comparison:

```bash
python -m malware_detection.tensorflow.experiments \
  --split hash --output-root runs/paper_hash_five
python -m malware_detection.pytorch.experiments --split hash \
  --reference-root runpod-results/runs/paper_hash_five \
  --output-root runs/torch_hash_five
```

The PyTorch command above uses the existing saved TensorFlow splits. To compare
with newly generated TensorFlow runs, set `--reference-root runs/paper_hash_five`.

## Paper comparison baselines

Train any of `rf`, `gb`, `svm`, `cnn`, or `lstm` using saved Transformer splits:

```bash
python -m pip install -r requirements/baselines.txt
python -m malware_detection.baselines.train --model rf --split hash --seed 42 \
  --split-file runpod-results/runs/paper_hash_five/seed_42/split.csv \
  --output runs/baseline_rf_hash_42
python -m malware_detection.baselines.experiments --split hash \
  --reference-root runpod-results/runs/paper_hash_five \
  --output-root runs/baselines_hash_five
```

The experiment command runs all five models across seeds 42-46. Use
`--models rf gb svm` or `--models cnn lstm` for a subset. See
[the baseline guide](docs/BASELINE_GUIDE.md) for architecture assumptions,
both split protocols, saved artifacts, and RunPod instructions. The new baseline
implementations are tested on small fixtures; their full experiment scores
remain to be measured.

## Checks and RunPod bundles

With both frameworks installed, run all tests, including forward equivalence:

```bash
python -m unittest discover -s tests -t . -v
python scripts/build_tensorflow_bundle.py
python scripts/build_torch_bundle.py
python scripts/build_baseline_bundle.py
```

The builders write archives under `artifacts/bundles/`, preserving this layout.
Original archives under `artifacts/bundles/legacy/` retain their former flat layout.
Existing experiment results and their recorded configurations are preserved.
Python entry points now run as modules (`python -m …`), rather than the old
top-level script names.

Read [the TensorFlow model guide](docs/MODEL_GUIDE.md),
[the TensorFlow RunPod guide](docs/RUNPOD_GUIDE.md),
[the PyTorch RunPod guide](docs/TORCH_RUNPOD_GUIDE.md), and
[the reproduction results](docs/REPRODUCTION_RESULTS.md).

Start Jupyter from the project root (`jupyter lab`). The notebook also resolves
its dataset when started from `notebooks/`. Open
`model-visualization/dist/index.html` in a browser for the annotated model diagram.
