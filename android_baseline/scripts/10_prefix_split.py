"""LightGBM on the default 92 features with prefix-disjoint folds.

Same model, sample, features and fold procedure as the "group" split of 04_train.py, but the grouping
unit is the package prefix (first two components, case-insensitive) whenever two or more apps share
it, so likely repackaged variants or same-family apps (e.g. com.iapp.*, xsld.mbb.*) are never split
between training and test, nor between fitting and early-stopping validation. Apps with a unique
prefix keep their own group key. Grouping ignores the label, which is stricter than needed.

Writes out/prefix_split/ (metrics.json, app_level_group.csv, folds_group.json, predictions,
importances). Compare with out/default/ (app-disjoint folds).

    .venv/bin/python -I android_baseline/scripts/10_prefix_split.py
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train04", Path(__file__).with_name("04_train.py"))
train04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train04)


def prefix_groups(s):
    """Grouping key per row: shared package prefix if 2+ apps have it, else the app's own group key."""
    apps = s.drop_duplicates("app_id")[["app_id", "group_key"]].copy()
    apps["prefix"] = apps.app_id.str.split(".").str[:2].str.join(".").str.lower()
    shared = apps.prefix.map(apps.prefix.value_counts()) >= 2
    apps["unit"] = np.where(shared, "prefix:" + apps.prefix, "key:" + apps.group_key)
    return s.app_id.map(apps.set_index("app_id").unit).to_numpy(), apps


def main():
    run = train04.OUT / "prefix_split"
    if run.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {run}")
    s, feats, X = train04.load_sample()
    keep = [i for i, f in enumerate(feats) if f not in train04.DEFAULT_DROP]
    X, feats = np.ascontiguousarray(X[:, keep]), [feats[i] for i in keep]
    y = (s["label"] == "malware").to_numpy().astype(int)
    groups, apps = prefix_groups(s)
    print(f"features {len(feats)}; apps {len(apps)}; grouping units {apps.unit.nunique()}; "
          f"apps in shared-prefix units {int(apps.unit.str.startswith('prefix:').sum())}", flush=True)
    run.mkdir(parents=True)

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=train04.SEED).split(np.zeros(len(y)), y, groups))
    rows, preds, fold_lists = [], [], []
    for k, (tr, te) in enumerate(folds):
        t0 = time.time()
        sub = StratifiedGroupKFold(10, shuffle=True, random_state=train04.SEED + 1)
        a, b = next(sub.split(np.zeros(len(tr)), y[tr], groups[tr]))
        fit_idx, va_idx = tr[a], tr[b]
        model, p = train04.fit_predict(X, y, fit_idx, va_idx, te)
        pred = (p >= 0.5).astype(int)
        m = train04.record_metrics(y[te], pred)
        m.update(fold=k, best_iteration=int(model.best_iteration_ or train04.PARAMS["n_estimators"]),
                 seconds=round(time.time() - t0))
        rows.append(m)
        print("prefix", m, flush=True)
        d = s.iloc[te][["row_id", "app_id", "label", "group_key", "pid", "row_idx"]].copy()
        d["split"], d["fold"], d["proba"], d["pred"] = "prefix", k, p.astype(np.float32), pred
        preds.append(d)
        units = lambda idx: set(groups[idx])
        ids = lambda idx: sorted(s["app_id"].iloc[idx].unique().tolist())
        fold_lists.append(dict(fold=k, test_apps=ids(te), train_apps=ids(fit_idx), inner_val_apps=ids(va_idx),
                               units_shared_train_test=len(units(fit_idx) & units(te)),
                               units_shared_fit_val=len(units(fit_idx) & units(va_idx))))
        pd.Series(model.booster_.feature_importance("gain"), index=feats).to_csv(
            run / f"importance_prefix_fold{k}.csv", header=["gain"])
        if fold_lists[-1]["units_shared_train_test"] or fold_lists[-1]["units_shared_fit_val"]:
            raise SystemExit("Grouping units overlap between partitions.")

    allp = pd.concat(preds, ignore_index=True)
    allp["correct"] = (allp["pred"] == (allp["label"] == "malware").astype(int)).astype(int)
    allp.drop(columns="correct").to_parquet(run / "predictions_prefix.parquet", compression="zstd", index=False)
    app_table = train04.app_level(allp)
    app_table.to_csv(run / "app_level_prefix.csv", index=False)
    (run / "folds_prefix.json").write_text(json.dumps(fold_lists))
    apps.to_csv(run / "grouping_units.csv", index=False)
    frame = pd.DataFrame(rows)
    yy = (allp["label"] == "malware").astype(int)
    summary = dict(
        per_fold=rows, record_f1_mean=float(frame.f1.mean()), record_f1_sd=float(frame.f1.std()),
        record_bal_acc_mean=float(frame.balanced_accuracy.mean()), record_bal_acc_sd=float(frame.balanced_accuracy.std()),
        pooled=train04.record_metrics(yy, allp["pred"]),
        app_vote_accuracy=float(app_table.vote_correct.mean()),
        app_vote_accuracy_by_class=app_table.groupby("label").vote_correct.mean().to_dict(),
        app_correct_fraction_mean=float(app_table.correct_frac.mean()),
        n_apps=int(len(app_table)), grouping_units=int(apps.unit.nunique()))
    (run / "metrics.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_fold"}, indent=1))


if __name__ == "__main__":
    main()
