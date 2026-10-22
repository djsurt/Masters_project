"""LightGBM baseline under (a) random-row 5-fold and (b) StratifiedGroupKFold 5-fold by group key.

Malware is the positive class. Training rows are class-weighted (balanced). Early stopping uses an
inner validation set carved from the training fold: app-disjoint (by group key) in (b), random rows
(stratified) in (a). Outer test folds are never used for fitting or early stopping.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CACHE = OUT / "cache"
SEED = 0
# Default feature set = variant 2: all features except the clock-like columns (config/clock_features.json).
# Pass --all-features to reproduce the original 101-feature baseline (writes to out/ instead of out/default/).
_CLK = json.loads((ROOT / "config" / "clock_features.json").read_text())
DEFAULT_DROP = _CLK["tier1_timestamps"] + _CLK["tier2_elapsed_time_accumulators"]
PARAMS = dict(objective="binary", n_estimators=300, learning_rate=0.1, num_leaves=63, max_bin=63,
              min_child_samples=200, subsample=0.5, subsample_freq=1, colsample_bytree=0.8,
              n_jobs=8, random_state=SEED, verbose=-1)


def load_sample():
    s = pd.read_parquet(OUT / "sample_row_ids.parquet")
    feats = json.loads((OUT / "features.json").read_text())["features"]
    if (CACHE / "X.npy").exists():
        return s, feats, np.load(CACHE / "X.npy", mmap_mode="r")
    CACHE.mkdir(exist_ok=True)
    X = np.empty((len(s), len(feats)), dtype=np.float32)
    pos = 0
    for (app, lab), g in s.groupby(["app_id", "label"], sort=False):  # s is grouped by app already
        assert g.index[0] == pos and g.index[-1] == pos + len(g) - 1
        t = pq.read_table(OUT / "parquet" / lab / f"{app}.parquet", columns=["row_idx"] + feats).to_pandas()
        t = t.set_index("row_idx").loc[g["row_idx"].to_numpy(), feats]
        X[pos:pos + len(g)] = t.to_numpy()
        pos += len(g)
    np.save(CACHE / "X.npy", X)
    return s, feats, X


def weights(y):
    n = np.bincount(y, minlength=2)
    return (len(y) / (2.0 * n))[y]


def fit_predict(X, y, tr, va, te):
    m = lgb.LGBMClassifier(**PARAMS)
    m.fit(X[tr], y[tr], sample_weight=weights(y[tr]), eval_set=[(X[va], y[va])],
          eval_sample_weight=[weights(y[va])], callbacks=[lgb.early_stopping(25, verbose=False)])
    return m, m.predict_proba(X[te])[:, 1]


def record_metrics(y, pred):
    return dict(f1=float(f1_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)), n=int(len(y)))


def app_level(df):
    g = df.groupby(["app_id", "label"]).agg(rows=("pred", "size"), correct_frac=("correct", "mean"),
                                           mal_frac=("pred", "mean")).reset_index()
    g["y"] = (g["label"] == "malware").astype(int)
    g["vote"] = (g["mal_frac"] >= 0.5).astype(int)  # exact ties go to malware
    g["vote_correct"] = (g["vote"] == g["y"]).astype(int)
    return g


if __name__ == "__main__":
    import sys
    s, feats, X = load_sample()
    RUN = OUT
    if "--all-features" not in sys.argv:
        keep = [i for i, f in enumerate(feats) if f not in DEFAULT_DROP]
        X, feats = np.ascontiguousarray(X[:, keep]), [feats[i] for i in keep]
        RUN = OUT / "default"
        RUN.mkdir(exist_ok=True)
    print("features:", len(feats), "->", RUN, flush=True)
    y = (s["label"] == "malware").to_numpy().astype(int)
    print("X", X.shape, "malware row share", y.mean().round(3), flush=True)
    splits = {
        "row": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)),
        "group": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, s["group_key"])),
    }
    summary, fold_lists = {}, {}
    for name, folds in splits.items():
        preds, rows, fl = [], [], []
        for k, (tr, te) in enumerate(folds):
            t0 = time.time()
            if name == "group":
                # app-disjoint inner validation: hold out ~10% of the training group keys
                sub = StratifiedGroupKFold(10, shuffle=True, random_state=SEED + 1)
                a, b = next(sub.split(np.zeros(len(tr)), y[tr], s["group_key"].to_numpy()[tr]))
                fit_idx, va_idx = tr[a], tr[b]
            else:
                fit_idx, va_idx = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED)
            model, p = fit_predict(X, y, fit_idx, va_idx, te)
            pred = (p >= 0.5).astype(int)
            m = record_metrics(y[te], pred)
            m.update(fold=k, best_iteration=int(model.best_iteration_ or PARAMS["n_estimators"]), seconds=round(time.time() - t0))
            rows.append(m)
            print(name, m, flush=True)
            d = s.iloc[te][["row_id", "app_id", "label", "group_key", "pid", "row_idx"]].copy()
            d["split"], d["fold"], d["proba"], d["pred"] = name, k, p.astype(np.float32), pred
            preds.append(d)
            ids = lambda idx: sorted(s["app_id"].iloc[idx].unique().tolist())
            fl.append(dict(fold=k, test_apps=ids(te), train_apps=ids(fit_idx), inner_val_apps=ids(va_idx),
                           inner_val_is_app_disjoint=name == "group",
                           apps_shared_train_test=len(set(ids(fit_idx)) & set(ids(te)))))
            imp = pd.Series(model.booster_.feature_importance("gain"), index=feats)
            imp.to_csv(RUN / f"importance_{name}_fold{k}.csv", header=["gain"])
        allp = pd.concat(preds, ignore_index=True)
        allp["correct"] = (allp["pred"] == (allp["label"] == "malware").astype(int)).astype(int)
        allp.drop(columns="correct").to_parquet(RUN / f"predictions_{name}.parquet", compression="zstd", index=False)
        apps = app_level(allp)
        apps.to_csv(RUN / f"app_level_{name}.csv", index=False)
        json.dump(fl, open(RUN / f"folds_{name}.json", "w"))
        yy = (allp["label"] == "malware").astype(int)
        mm = pd.DataFrame(rows)
        summary[name] = dict(
            per_fold=rows,
            record_f1_mean=float(mm.f1.mean()), record_f1_sd=float(mm.f1.std()),
            record_bal_acc_mean=float(mm.balanced_accuracy.mean()), record_bal_acc_sd=float(mm.balanced_accuracy.std()),
            pooled=record_metrics(yy, allp["pred"]),
            app_vote_accuracy=float(apps.vote_correct.mean()),
            app_vote_accuracy_by_class=apps.groupby("label").vote_correct.mean().to_dict(),
            app_balanced_vote_accuracy=float(apps.groupby("label").vote_correct.mean().mean()),
            app_correct_fraction_mean=float(apps.correct_frac.mean()),
            app_correct_fraction_quantiles=apps.groupby("label").correct_frac.quantile([.05, .25, .5, .75]).unstack().to_dict("index"),
            n_apps=int(len(apps)), n_vote_ties=int((apps.mal_frac == 0.5).sum()))
        print(name, json.dumps({k: v for k, v in summary[name].items() if k != "per_fold"}, indent=1), flush=True)
    json.dump(summary, open(RUN / "metrics.json", "w"), indent=1)
    print("done")
