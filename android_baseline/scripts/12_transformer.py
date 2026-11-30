"""Paper Transformer vs LightGBM vs Random Forest on the Android PCB sample, on LightGBM's exact folds.

Design: docs/superpowers/specs/2026-10-24-android-transformer-design.md (see its 2026-11-28 update).

Training and inner-validation rows are capped at K rows per app (drawn once, before any split, from the
2,000-row sample). Test rows are always the full LightGBM test fold, so test sets match `04_train.py`.

    python -I android_baseline/scripts/12_transformer.py folds              # rebuild + verify LightGBM folds
    python -I android_baseline/scripts/12_transformer.py subset --cap 200   # per-app row cap
    python -I android_baseline/scripts/12_transformer.py queue --workers 4 --threads 2
    python -I android_baseline/scripts/12_transformer.py summarize

One run (normally started by `queue`):

    python -I android_baseline/scripts/12_transformer.py run --model transformer --split group \
        --scaling minmax --fold 0 [--train-apps 500]

Malware is the positive class. Scalers are fitted on the fold's (capped) training rows only. Every run writes
`metrics.json` last, so a folder without it is an incomplete run and is never silently overwritten.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # android_baseline/
REPO = ROOT.parent
OUT = ROOT / "out"
RUNS = OUT / "transformer"
SEED = 0
LC_SIZES = (250, 500, 1000, 2000)                    # learning-curve training-app counts ("all" = full run)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _LazyModule:
    """Load a script module on first attribute access.

    04_train.py imports lightgbm. On macOS, lightgbm (Homebrew libomp) and torch (its bundled libomp) deadlock or
    segfault when both start OpenMP threads in one process, and importing lightgbm before torch is enough to crash
    multi-threaded torch. So each run uses only one of them: Transformer runs import torch first, tree-model runs
    never import torch.
    """

    def __init__(self, name, path):
        self._spec, self._module = (name, path), None

    def __getattr__(self, attr):
        if self._module is None:
            self._module = _load(*self._spec)
        return getattr(self._module, attr)


m03 = _load("sample03", ROOT / "scripts" / "03_sample.py")
m04 = _LazyModule("train04", ROOT / "scripts" / "04_train.py")


# ---------------------------------------------------------------- data, folds, subset

def default_features(feats):
    """Column positions and names of the 92-feature default set, in 04_train.py's order."""
    keep = [i for i, f in enumerate(feats) if f not in m04.DEFAULT_DROP]
    return keep, [feats[i] for i in keep]


def labels(s):
    return (s["label"] == "malware").to_numpy().astype(int)


def make_roles(s, split):
    """Per fold, an int8 array over sample rows: 0 = fit, 1 = inner validation, 2 = test, as in 04_train.py."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
    y = labels(s)
    if split == "row":
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)
    else:
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, s["group_key"])
    roles = []
    for tr, te in folds:
        if split == "group":
            sub = StratifiedGroupKFold(10, shuffle=True, random_state=SEED + 1)
            a, b = next(sub.split(np.zeros(len(tr)), y[tr], s["group_key"].to_numpy()[tr]))
            fit_idx, va_idx = tr[a], tr[b]
        else:
            fit_idx, va_idx = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED)
        r = np.full(len(y), -1, dtype=np.int8)
        r[fit_idx], r[va_idx], r[te] = 0, 1, 2
        assert (r >= 0).all()
        roles.append(r)
    return np.stack(roles)


def verify_roles(s, split, roles, stored_dir):
    """Raise unless the rebuilt folds equal LightGBM's stored folds."""
    if split == "group":
        stored = json.loads((stored_dir / "folds_group.json").read_text())
        apps = s["app_id"].to_numpy()
        for k, f in enumerate(stored):
            for role, key in ((0, "train_apps"), (1, "inner_val_apps"), (2, "test_apps")):
                got = sorted(set(apps[roles[k] == role]))
                if got != f[key]:
                    raise AssertionError(f"group fold {k} {key} differs from LightGBM")
            sets = [set(apps[roles[k] == r]) for r in (0, 1, 2)]
            if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
                raise AssertionError(f"group fold {k} shares apps between roles")
    else:
        p = pd.read_parquet(stored_dir / "predictions_row.parquet", columns=["row_id", "fold"])
        stored_fold = p.set_index("row_id")["fold"].reindex(s["row_id"]).to_numpy()
        test_fold = np.argmax(roles == 2, axis=0)
        if np.isnan(stored_fold.astype(float)).any() or not (stored_fold == test_fold).all():
            raise AssertionError("row-split test folds differ from LightGBM's stored fold column")


def cap_subset(s, cap):
    """Boolean mask over sample rows: up to `cap` rows per app, proportional by thread, seed 0 (03_sample.py rule)."""
    mask = np.zeros(len(s), dtype=bool)
    apps = s["app_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, apps[1:] != apps[:-1]])
    ends = np.r_[starts[1:], len(s)]
    if len(set(apps[starts])) != len(starts):
        raise AssertionError("sample rows are not grouped by app")
    pids = s["pid"].to_numpy()
    for a, b in zip(starts, ends):
        n = b - a
        if n <= cap:
            mask[a:b] = True
            continue
        rng = np.random.default_rng([SEED, int(hashlib.sha256(apps[a].encode()).hexdigest()[:8], 16)])
        threads, inv, sizes = np.unique(pids[a:b], return_inverse=True, return_counts=True)
        if len(threads) > cap:
            alloc = np.zeros(len(threads), dtype=int)
            alloc[rng.choice(len(threads), cap, replace=False)] = 1
        else:
            alloc = m03.allocate(sizes, cap)
        order = np.argsort(inv, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        for t in range(len(threads)):
            if alloc[t]:
                mask[a + order[bounds[t]:bounds[t + 1]][rng.choice(sizes[t], alloc[t], replace=False)]] = True
    return mask


def learning_curve_apps(fit_apps, app_label, n, fold):
    """Nested, label-stratified subset of `n` training apps (prefix of one fixed permutation per class)."""
    fit_apps = sorted(fit_apps)
    if n >= len(fit_apps):
        return set(fit_apps)
    rng = np.random.default_rng([SEED, fold])
    chosen = []
    mal = [a for a in fit_apps if app_label[a] == 1]
    ben = [a for a in fit_apps if app_label[a] == 0]
    n_mal = int(round(n * len(mal) / len(fit_apps)))
    for group, take in ((mal, n_mal), (ben, n - n_mal)):
        perm = rng.permutation(len(group))
        chosen += [group[i] for i in perm[:take]]
    return set(chosen)


# ---------------------------------------------------------------- scaling

def signed_log(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


class Scaler:
    """Min-Max fitted on training rows (sklearn rule: zero range -> scale 1), optional signed log1p first."""

    def __init__(self, kind):
        if kind not in ("minmax", "log"):
            raise ValueError(kind)
        self.kind = kind

    def _pre(self, x):
        return signed_log(x) if self.kind == "log" else np.asarray(x, dtype=np.float64)

    def fit(self, x):
        z = self._pre(x)
        self.min_, self.max_ = z.min(axis=0), z.max(axis=0)
        span = self.max_ - self.min_
        self.span_ = np.where(span == 0, 1.0, span)
        return self

    def transform(self, x):
        return ((self._pre(x) - self.min_) / self.span_).astype(np.float32)


# ---------------------------------------------------------------- models

def train_transformer(xf, yf, xv, yv, threads, max_epochs=20, patience=3, batch=64, log=print, device="cpu"):
    import torch
    from torch import nn
    sys.path.insert(0, str(REPO))
    from malware_detection.pytorch.model import PaperTransformer
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # On CUDA some kernels have no deterministic version; warn instead of failing (results may differ in the
    # last digits between reruns). CUBLAS_WORKSPACE_CONFIG is set by `queue` for deterministic cuBLAS.
    torch.use_deterministic_algorithms(True, warn_only=device != "cpu")
    if device != "cpu":
        torch.cuda.manual_seed_all(SEED)
    model = PaperTransformer(num_features=xf.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-7)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    to = lambda a: torch.from_numpy(a).to(device)
    xf_t, yf_t, wf_t = to(xf), to(yf.astype(np.float32)), to(m04.weights(yf).astype(np.float32))
    xv_t, yv_t, wv_t = to(xv), to(yv.astype(np.float32)), to(m04.weights(yv).astype(np.float32))
    gen = torch.Generator().manual_seed(SEED)
    history, best = [], (float("inf"), None, None)
    wait = 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(yf_t), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            optimizer.zero_grad(set_to_none=True)
            loss = (bce(model(xf_t[idx]), yf_t[idx]) * wf_t[idx]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        val_loss = float((bce(predict_logits(model, xv_t), yv_t) * wv_t).sum() / len(yv_t))
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
        history.append(dict(epoch=epoch, train_loss=float(total) / len(order), val_loss=val_loss,
                            seconds=round(time.time() - t0, 1)))
        log(f"epoch {epoch}: train {history[-1]['train_loss']:.4f} val {val_loss:.4f} ({history[-1]['seconds']} s)")
        if val_loss < best[0]:
            best = (val_loss, epoch, {k: v.clone() for k, v in model.state_dict().items()})
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best[2])
    return model, history, best[1]


def predict_logits(model, x, batch=8192):
    """Logits for x (moved to the model's device in batches); returned on the same device as x."""
    import torch
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        return torch.cat([model(x[i:i + batch].to(device)).to(x.device) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- one run

def run_name(model, split, scaling, train_apps):
    return f"{model}_{split}_{scaling}" + (f"_n{train_apps}" if train_apps else "")


def load_data():
    s, feats, X = m04.load_sample()
    keep, names = default_features(feats)
    return s, names, X, keep


def rows_matrix(X, keep, rows):
    """Selected sample rows and default feature columns as float32 (rows must be sorted)."""
    return np.ascontiguousarray(X[rows][:, keep], dtype=np.float32)


def metrics_for(y, pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score
    m = m04.record_metrics(y, pred)
    m.update(accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
             recall=float(recall_score(y, pred, zero_division=0)))
    return m


def cmd_run(args):
    root = RUNS / f"K{args.cap}"
    out = root / run_name(args.model, args.split, args.scaling, args.train_apps) / f"fold{args.fold}"
    if (out / "metrics.json").is_file():
        print("already complete:", out)
        return
    if out.exists():
        sys.exit(f"Incomplete earlier run; inspect and delete it first: {out}")
    if args.model == "transformer" and args.scaling not in ("minmax", "log"):
        sys.exit("transformer needs --scaling minmax or log")
    if args.model != "transformer" and args.scaling != "raw":
        sys.exit("tree models use --scaling raw")
    if args.model == "transformer":
        import torch  # noqa: F401  (before 04_train.py loads lightgbm; see _LazyModule)
    out.mkdir(parents=True)
    t_start = time.time()
    s, names, X, keep = load_data()
    y = labels(s)
    role = np.load(RUNS / "folds" / f"{args.split}.npz")["roles"][args.fold]
    subset = np.load(root / "subset.npy")
    if len(subset) != len(s) or len(role) != len(s):
        raise AssertionError("fold or subset file does not match the sample")
    fit = np.flatnonzero((role == 0) & subset)
    va = np.flatnonzero((role == 1) & subset)
    te = np.flatnonzero(role == 2)
    if args.train_apps:
        app_label = dict(zip(s["app_id"], y))
        apps = s["app_id"].to_numpy()
        chosen = learning_curve_apps(set(apps[fit]), app_label, args.train_apps, args.fold)
        fit = fit[np.isin(apps[fit], list(chosen))]
    xf, xv = rows_matrix(X, keep, fit), rows_matrix(X, keep, va)
    log_file = (out / "train.log").open("w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"{out.relative_to(RUNS)}: fit {len(fit):,} rows / {s['app_id'].iloc[fit].nunique()} apps, "
        f"val {len(va):,}, test {len(te):,}")
    best_epoch, history = None, None
    if args.model == "transformer":
        import torch
        scaler = Scaler(args.scaling).fit(xf)
        np.savez(out / "scaler.npz", min=scaler.min_, span=scaler.span_, kind=args.scaling)
        model, history, best_epoch = train_transformer(scaler.transform(xf), y[fit], scaler.transform(xv), y[va],
                                                       args.threads, max_epochs=args.epochs, log=log,
                                                       device=args.device)
        torch.save(model.state_dict(), out / "best.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        proba = []
        for i in range(0, len(te), 200_000):
            chunk = torch.from_numpy(scaler.transform(rows_matrix(X, keep, te[i:i + 200_000])))
            proba.append(torch.sigmoid(predict_logits(model, chunk)).cpu().numpy())
        proba = np.concatenate(proba)
    elif args.model == "lightgbm":
        import lightgbm as lgb
        params = dict(m04.PARAMS, n_jobs=args.threads)
        model = lgb.LGBMClassifier(**params)
        model.fit(xf, y[fit], sample_weight=m04.weights(y[fit]), eval_set=[(xv, y[va])],
                  eval_sample_weight=[m04.weights(y[va])], callbacks=[lgb.early_stopping(25, verbose=False)])
        best_epoch = int(model.best_iteration_ or params["n_estimators"])
        proba = np.concatenate([model.predict_proba(rows_matrix(X, keep, te[i:i + 500_000]))[:, 1]
                                for i in range(0, len(te), 500_000)])
    else:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, max_features="sqrt", class_weight="balanced",
                                       n_jobs=args.threads, random_state=SEED)
        model.fit(xf, y[fit])
        proba = np.concatenate([model.predict_proba(rows_matrix(X, keep, te[i:i + 500_000]))[:, 1]
                                for i in range(0, len(te), 500_000)])
    pred = (proba >= 0.5).astype(int)
    d = s.iloc[te][["row_id", "app_id", "label"]].copy()
    d["fold"], d["proba"], d["pred"] = args.fold, proba.astype(np.float32), pred
    d.to_parquet(out / "predictions.parquet", compression="zstd", index=False)
    m = metrics_for(y[te], pred)
    m.update(fold=args.fold, best_epoch=best_epoch, seconds=round(time.time() - t_start))
    torch = sys.modules.get("torch")
    config = dict(model=args.model, split=args.split, scaling=args.scaling, fold=args.fold, cap=args.cap,
                  train_apps=args.train_apps, n_fit_rows=int(len(fit)), n_fit_apps=int(s["app_id"].iloc[fit].nunique()),
                  n_val_rows=int(len(va)), n_test_rows=int(len(te)), features=names, threads=args.threads,
                  seed=SEED, max_epochs=args.epochs if args.model == "transformer" else None,
                  device=args.device if args.model == "transformer" else "cpu",
                  gpu=torch.cuda.get_device_name(0) if args.model == "transformer" and args.device == "cuda" else None,
                  python=platform.python_version(), torch=torch.__version__ if torch else None,
                  platform=platform.platform(),
                  deviations=DEVIATIONS[args.model])
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    (out / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    log(f"done: {json.dumps(m)}")
    log_file.close()


DEVIATIONS = {
    "transformer": ["class-weighted BCE (balanced, as LightGBM); equals plain BCE on balanced data",
                    "training/inner-validation rows capped per app (see cap)"],
    "lightgbm": ["training/inner-validation rows capped per app (see cap)", "n_jobs set to the worker's threads"],
    "rf": ["class_weight='balanced' (paper RF: None)", "training rows capped per app (see cap)",
           "inner-validation rows unused"],
}


# ---------------------------------------------------------------- setup commands

def cmd_folds(args):
    folder = RUNS / "folds"
    folder.mkdir(parents=True, exist_ok=True)
    s, _, _, _ = load_data()
    for split in ("group", "row"):
        target = folder / f"{split}.npz"
        if target.exists():
            print("exists:", target)
            continue
        roles = make_roles(s, split)
        verify_roles(s, split, roles, OUT / "default")
        np.savez_compressed(target, roles=roles)
        print(f"{split}: rebuilt and verified against LightGBM's stored folds -> {target}")


def cmd_subset(args):
    root = RUNS / f"K{args.cap}"
    if (root / "subset.npy").exists():
        sys.exit(f"exists: {root / 'subset.npy'}")
    root.mkdir(parents=True, exist_ok=True)
    s, _, _, _ = load_data()
    mask = cap_subset(s, args.cap)
    np.save(root / "subset.npy", mask)
    per_app = pd.Series(mask).groupby(s["app_id"].to_numpy()).sum()
    info = dict(cap=args.cap, rows=int(mask.sum()), apps=int(len(per_app)), min_rows_per_app=int(per_app.min()),
                apps_below_cap=int((per_app < args.cap).sum()))
    (root / "subset.json").write_text(json.dumps(info, indent=1) + "\n")
    print(info)


def all_jobs():
    jobs = []
    for k in range(5):
        jobs += [("transformer", "group", "minmax", k, 0), ("lightgbm", "group", "raw", k, 0),
                 ("rf", "group", "raw", k, 0)]
    for k in range(5):
        jobs += [("lightgbm", "row", "raw", k, 0)]
        jobs += [(m, "group", "raw", k, n) for n in LC_SIZES for m in ("lightgbm", "rf")]
    for k in range(5):
        jobs += [("transformer", "row", "minmax", k, 0), ("transformer", "group", "log", k, 0)]
    for n in LC_SIZES:
        jobs += [("transformer", "group", "minmax", k, n) for k in range(5)]
    return jobs


def cmd_queue(args):
    root = RUNS / f"K{args.cap}"
    todo = [j for j in all_jobs() if not (root / run_name(j[0], j[1], j[2], j[4]) / f"fold{j[3]}" / "metrics.json").is_file()]
    stale = [j for j in todo if (root / run_name(j[0], j[1], j[2], j[4]) / f"fold{j[3]}").exists()]
    if stale:
        sys.exit("Incomplete runs; inspect and delete them first:\n" +
                 "\n".join(str(root / run_name(j[0], j[1], j[2], j[4]) / f"fold{j[3]}") for j in stale))
    print(f"{len(todo)} of {len(all_jobs())} runs to do", flush=True)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")

    def launch(job):
        model, split, scaling, fold, n = job
        on_gpu = model == "transformer" and args.gpu_workers > 0
        cmd = [sys.executable, "-I", str(Path(__file__)), "run", "--model", model, "--split", split,
               "--scaling", scaling, "--fold", str(fold), "--cap", str(args.cap), "--threads", str(args.threads),
               "--device", "cuda" if on_gpu else "cpu"]
        if n:
            cmd += ["--train-apps", str(n)]
        name = f"{run_name(model, split, scaling, n)}_fold{fold}"
        with (logs / f"{name}.log").open("w") as stream:
            code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env).returncode
        print(("ok  " if code == 0 else f"FAILED ({code}) ") + name, flush=True)
        return code

    # With --gpu-workers, Transformer runs use their own pool on the GPU while tree models use the CPU pool.
    gpu_jobs = [j for j in todo if j[0] == "transformer"] if args.gpu_workers else []
    cpu_jobs = [j for j in todo if j not in gpu_jobs]
    with ThreadPoolExecutor(args.workers) as cpu_pool, ThreadPoolExecutor(max(args.gpu_workers, 1)) as gpu_pool:
        futures = [cpu_pool.submit(launch, j) for j in cpu_jobs] + [gpu_pool.submit(launch, j) for j in gpu_jobs]
        codes = [f.result() for f in futures]
    print(f"finished: {codes.count(0)} ok, {len(codes) - codes.count(0)} failed", flush=True)


# ---------------------------------------------------------------- summary

def summarize_group(folder):
    folds = sorted(folder.glob("fold*/metrics.json"))
    rows = [json.loads(p.read_text()) for p in folds]
    preds = pd.concat([pd.read_parquet(p.parent / "predictions.parquet") for p in folds], ignore_index=True)
    preds["correct"] = (preds["pred"] == (preds["label"] == "malware").astype(int)).astype(int)
    apps = m04.app_level(preds)
    mm = pd.DataFrame(rows)
    yy = (preds["label"] == "malware").astype(int)
    out = dict(
        folds_complete=len(rows), per_fold=rows,
        record_f1_mean=float(mm.f1.mean()), record_f1_sd=float(mm.f1.std()),
        record_bal_acc_mean=float(mm.balanced_accuracy.mean()), record_bal_acc_sd=float(mm.balanced_accuracy.std()),
        record_accuracy_mean=float(mm.accuracy.mean()), record_precision_mean=float(mm.precision.mean()),
        record_recall_mean=float(mm.recall.mean()),
        pooled=metrics_for(yy, preds["pred"]),
        app_vote_accuracy=float(apps.vote_correct.mean()),
        app_vote_accuracy_by_class=apps.groupby("label").vote_correct.mean().to_dict(),
        app_balanced_vote_accuracy=float(apps.groupby("label").vote_correct.mean().mean()),
        app_correct_fraction_mean=float(apps.correct_frac.mean()),
        app_correct_fraction_quantiles=apps.groupby("label").correct_frac.quantile([.05, .25, .5, .75]).unstack().to_dict("index"),
        n_apps=int(len(apps)), n_vote_ties=int((apps.mal_frac == 0.5).sum()))
    # Per-fold app vote accuracy, for a mean +/- SD comparable across learning-curve sizes.
    fold_vote = preds.groupby("fold").apply(lambda g: m04.app_level(g).vote_correct.mean(), include_groups=False)
    out.update(app_vote_accuracy_fold_mean=float(fold_vote.mean()), app_vote_accuracy_fold_sd=float(fold_vote.std()))
    return out, apps


def cmd_summarize(args):
    root = RUNS / f"K{args.cap}"
    summary, curve = {}, []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ("logs",)):
        if not list(folder.glob("fold*/metrics.json")):
            continue
        summary[folder.name], apps = summarize_group(folder)
        apps.to_csv(folder / "app_level.csv", index=False)
        v = summary[folder.name]
        print(f"{folder.name:32s} folds {v['folds_complete']}  F1 {v['record_f1_mean']:.4f} ± {v['record_f1_sd']:.4f}"
              f"  app vote {v['app_vote_accuracy']:.4f}")
        model, split, scaling, *rest = folder.name.split("_")
        if split == "group" and scaling in ("minmax", "raw"):
            n = int(rest[0][1:]) if rest else None
            curve.append(dict(model=model, train_apps=n or "all", folds=v["folds_complete"],
                              record_f1_mean=v["record_f1_mean"], record_f1_sd=v["record_f1_sd"],
                              app_vote_accuracy_mean=v["app_vote_accuracy_fold_mean"],
                              app_vote_accuracy_sd=v["app_vote_accuracy_fold_sd"]))
    (root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    pd.DataFrame(curve).to_csv(root / "learning_curve.csv", index=False)
    print("saved", root / "summary.json", "and", root / "learning_curve.csv")


def cmd_bench(args):
    """Training throughput of the paper Transformer (92 features, batch 64) on random data."""
    import torch
    sys.path.insert(0, str(REPO))
    from malware_detection.pytorch.model import PaperTransformer
    torch.set_num_threads(args.threads)
    model = PaperTransformer(num_features=92).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x, y = torch.rand(64, 92, device=args.device), torch.randint(0, 2, (64,), device=args.device).float()
    sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)
    steps, t0 = 0, None
    while True:
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        optimizer.step()
        steps += 1
        if t0 is None and steps == 50:      # warm-up done; start timing
            sync(); t0, steps = time.time(), 0
        if t0 and steps % 100 == 0:
            sync()
            if time.time() - t0 >= args.seconds:
                break
    rate = steps * 64 / (time.time() - t0)
    print(f"{args.device}: {rate:,.0f} training rows/s per process", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("folds")
    p = sub.add_parser("bench")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seconds", type=float, default=15)
    for name in ("subset", "queue", "summarize", "run"):
        p = sub.add_parser(name)
        p.add_argument("--cap", type=int, default=200)
        if name in ("queue", "run"):
            p.add_argument("--threads", type=int, default=2)
        if name == "queue":
            p.add_argument("--workers", type=int, default=4, help="CPU worker processes")
            p.add_argument("--gpu-workers", type=int, default=0,
                           help="Transformer processes sharing the GPU (0: Transformer runs on the CPU pool)")
        if name == "run":
            p.add_argument("--model", choices=["transformer", "lightgbm", "rf"], required=True)
            p.add_argument("--split", choices=["row", "group"], required=True)
            p.add_argument("--scaling", choices=["minmax", "log", "raw"], required=True)
            p.add_argument("--fold", type=int, choices=range(5), required=True)
            p.add_argument("--train-apps", type=int, default=0, help="learning curve: number of training apps")
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    {"folds": cmd_folds, "bench": cmd_bench, "subset": cmd_subset, "queue": cmd_queue, "summarize": cmd_summarize,
     "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
