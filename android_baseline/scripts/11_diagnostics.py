"""Kaggle-style leakage diagnostics on Android (default 92 features), on a per-app subsample.

For each of two splits, both 5-fold and with equal training size:
  row: every app's sampled rows are spread over the folds (an app is in training and test at once);
  app: the app-disjoint folds of out/default/folds_group.json (the LightGBM baseline's test apps),
run
  1. a 1-NN lookup classifier (Euclidean, Min-Max scaled on the training fold), scored per row
     (malware F1, balanced accuracy) and per app (majority vote);
  2. nearest-neighbour distances from each test row to the training rows: distance, share of exact
     copies, share whose nearest neighbour comes from the same app.
Then, on the app split only,
  3. a depth-3 decision tree on each feature alone (row F1, balanced accuracy, app vote accuracy),
     plus the class AUC of each app's median value (no training).

ROWS_PER_APP rows are drawn per app (seeded) from the 8M-row sample, so neighbour searches stay
tractable; 1-NN numbers are therefore for a thinner reference set than LightGBM saw.

    .venv/bin/python -I android_baseline/scripts/11_diagnostics.py
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

spec = importlib.util.spec_from_file_location("train04", Path(__file__).with_name("04_train.py"))
train04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train04)

ROWS_PER_APP = 60
SEED = 0
EXACT = 1e-6


def subsample(s, per_app, seed):
    rng = np.random.default_rng(seed)
    picks = [rng.choice(idx, size=min(per_app, len(idx)), replace=False)
             for idx in s.groupby("app_id", sort=False).indices.values()]
    return np.sort(np.concatenate(picks))


def folds_for(split, y, apps):
    """Five (train, test) position arrays over the subsample."""
    if split == "row":
        return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y))
    saved = json.loads((train04.OUT / "default" / "folds_group.json").read_text())
    positions = np.arange(len(y))
    return [(positions[~test], positions[test]) for test in (np.isin(apps, f["test_apps"]) for f in saved)]


def scores(y, pred, apps):
    frame = pd.DataFrame({"app": apps, "y": y, "correct": y == pred})
    per_app = frame.groupby("app").agg(y=("y", "first"), correct=("correct", "mean"))
    vote = per_app.correct > 0.5
    return {"row_f1": float(f1_score(y, pred)), "row_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "app_vote_accuracy": float(vote.mean()),
            "app_vote_accuracy_benign": float(vote[per_app.y == 0].mean()),
            "app_vote_accuracy_malware": float(vote[per_app.y == 1].mean()), "apps": int(len(per_app))}


def neighbour_pass(split, folds, X, y, apps):
    preds, ys, test_apps, dist, same_app = [], [], [], [], []
    for k, (tr, te) in enumerate(folds):
        t0 = time.time()
        scaler = MinMaxScaler().fit(X[tr])
        nn = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(scaler.transform(X[tr]))
        d, i = nn.kneighbors(scaler.transform(X[te]))
        j = tr[i[:, 0]]  # positions in the subsample
        preds.append(y[j]); ys.append(y[te]); test_apps.append(apps[te])
        dist.append(d[:, 0]); same_app.append(apps[j] == apps[te])
        print(f"{split} fold {k}: train {len(tr)} test {len(te)} {time.time() - t0:.0f}s", flush=True)
    pred, yy, ta, dd, sa = map(np.concatenate, (preds, ys, test_apps, dist, same_app))
    result = {"knn": scores(yy, pred, ta),
              "distance": {"median": float(np.median(dd)), "p90": float(np.percentile(dd, 90)),
                           "share_exact_copy": float(np.mean(dd <= EXACT)),
                           "share_within_0.01": float(np.mean(dd <= 0.01)),
                           "share_nearest_from_same_app": float(np.mean(sa))}}
    rows = pd.DataFrame({"split": split, "app_id": ta, "label": yy, "distance": dd, "nearest_same_app": sa,
                         "knn_correct": pred == yy})
    return result, rows


def single_feature(folds, X, y, apps, feats):
    medians = pd.DataFrame(X, columns=feats).groupby(apps).median()
    labels = pd.Series(y).groupby(apps).first().loc[medians.index]
    table = []
    for c, name in enumerate(feats):
        preds, ys, ta = [], [], []
        for tr, te in folds:
            tree = DecisionTreeClassifier(max_depth=3, random_state=SEED, class_weight="balanced")
            preds.append(tree.fit(X[tr][:, [c]], y[tr]).predict(X[te][:, [c]])); ys.append(y[te]); ta.append(apps[te])
        sc = scores(*map(np.concatenate, (ys, preds, ta)))
        auc = roc_auc_score(labels, medians[name]) if medians[name].nunique() > 1 else 0.5
        table.append({"feature": name, "app_median_auc_strength": max(auc, 1 - auc), **sc})
    return pd.DataFrame(table).sort_values("app_vote_accuracy", ascending=False)


def main():
    out = train04.OUT / "diagnostics"
    if out.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {out}")
    s, feats, X = train04.load_sample()
    keep = [i for i, f in enumerate(feats) if f not in train04.DEFAULT_DROP]
    sub = subsample(s, ROWS_PER_APP, SEED)
    feats = [feats[i] for i in keep]
    Xs = np.asarray(X[sub], dtype=np.float32)[:, keep]  # only the subsampled rows are read
    y = (s["label"] == "malware").to_numpy().astype(int)[sub]
    apps = s.app_id.to_numpy()[sub]
    print(f"features {len(feats)}; subsample {len(sub)} rows from {len(set(apps))} apps", flush=True)

    summary, per_row = {"rows_per_app": ROWS_PER_APP, "subsample_rows": int(len(sub)), "features": len(feats)}, []
    for split in ("row", "app"):
        summary[split], rows = neighbour_pass(split, folds_for(split, y, apps), Xs, y, apps)
        per_row.append(rows)
        print(split, json.dumps(summary[split], indent=1), flush=True)
    single = single_feature(folds_for("app", y, apps), Xs, y, apps, feats)
    print(single.head(15).round(3).to_string(index=False))

    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.concat(per_row).to_csv(out / "per_row.csv.gz", index=False)
    single.to_csv(out / "single_feature.csv", index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
