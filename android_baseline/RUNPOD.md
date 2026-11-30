# Android Transformer comparison on RunPod

Runs `scripts/12_transformer.py`: the paper's Transformer, LightGBM and Random Forest on LightGBM's exact Android
folds, with training rows capped at 200 per app, plus the learning curve. Design and run list:
`docs/superpowers/specs/2026-10-24-android-transformer-design.md` (2026-11-28 update). 90 runs in total. The
Transformer runs share the GPU, and the tree models run on the pod's CPU at the same time.

## 1. Build the bundle (on the Mac)

The fold and cap files must exist first (`12_transformer.py folds` and `subset --cap 200`; both are already
built and checked against LightGBM's stored folds).

```bash
.venv/bin/python scripts/build_android_bundle.py      # about 400 MB
runpodctl send artifacts/bundles/runpod-android-reproduction.tar.gz
```

## 2. Pod

- A GPU pod with a CUDA PyTorch image (Python 3.11 or newer), for example a community RTX 3090 or A5000.
- At least 8 vCPUs and 32 GB RAM (the tree models run on the CPU), and about 30 GB of disk at `/workspace`.

```bash
cd /workspace
runpodctl receive CODE
tar --no-same-owner --no-same-permissions --touch -xzf runpod-android-reproduction.tar.gz
cd android-reproduction
python -m pip install -r requirements/android_baseline.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
nproc; free -g
python -m unittest discover -s tests/android -t . -v
```

Keep the image's CUDA build of torch; the requirements file does not reinstall it.

## 3. Timing check (2 minutes)

```bash
python -I android_baseline/scripts/12_transformer.py bench --device cuda
for i in 1 2 3 4; do python -I android_baseline/scripts/12_transformer.py bench --device cuda & done; wait
```

The second command shows the speed per process when four Transformer runs share the GPU. Use the number of
concurrent processes that gives the highest total (rows/s × processes) as `--gpu-workers`.

Rough cost: one epoch of all 35 Transformer runs is about 13 million training rows, so the job trains on
about 100 million rows if runs stop after about 8 epochs (about 260 million if every run uses all 20), plus
about 56 million test rows of inference.
Divide by the total rows/s to get hours, then multiply by the pod's hourly price.

## 4. Run

Run inside `tmux` (or with `nohup`) so it survives a closed browser tab:

```bash
tmux new -s runs
python -I android_baseline/scripts/12_transformer.py queue --gpu-workers 4 --workers 6 --threads 2 \
  2>&1 | tee android_baseline/out/transformer/queue.log
```

- `--workers` is the number of CPU processes for the tree models, each using `--threads` cores. Keep
  workers × threads at or below `nproc`, minus 2 for the GPU processes.
- Each run's log is in `android_baseline/out/transformer/K200/logs/`.
- The queue is resumable: finished runs (with `metrics.json`) are skipped. A run that was stopped partway
  leaves a folder without `metrics.json`; the queue refuses to start until you delete that folder.

## 5. Summarize and download

```bash
python -I android_baseline/scripts/12_transformer.py summarize
tar --exclude='*.npy' -czf android-results.tar.gz android_baseline/out/transformer/K200
runpodctl send android-results.tar.gz
```

On the Mac, unpack it into the repo root (`tar -xzf android-results.tar.gz`). Download before stopping
the pod, because the results exist only on the pod until then.
