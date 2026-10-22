"""Grouped-split LightGBM with feature subsets removed. Same sample, same folds and params as 04_train.py."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
spec = importlib.util.spec_from_file_location("t4", ROOT / "scripts" / "04_train.py")
t4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t4)

cfg = json.loads((ROOT / "config" / "clock_features.json").read_text())
clock = cfg["tier1_timestamps"] + cfg["tier2_elapsed_time_accumulators"]
variants = {"v1_no_flagged_two": cfg["variants"]["v1_no_flagged_two"],
            "v2_no_clock": clock,
            "v3_no_clock_no_hiwater_rss": clock + ["mm_struct_hiwater_rss"]}

s, feats, Xall = t4.load_sample()
y = (s["label"] == "malware").to_numpy().astype(int)
gk = s["group_key"].to_numpy()
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=t4.SEED).split(np.zeros(len(y)), y, gk))
(OUT / "ablation").mkdir(exist_ok=True)
results = {}
for name, drop in variants.items():
    assert set(drop) <= set(feats)
    keep = [i for i, f in enumerate(feats) if f not in drop]
    names = [feats[i] for i in keep]
    X = np.ascontiguousarray(Xall[:, keep])
    rows, imps, preds = [], [], []
    for k, (tr, te) in enumerate(folds):
        sub = StratifiedGroupKFold(10, shuffle=True, random_state=t4.SEED + 1)
        a, b = next(sub.split(np.zeros(len(tr)), y[tr], gk[tr]))
        m, p = t4.fit_predict(X, y, tr[a], tr[b], te)
        pred = (p >= 0.5).astype(int)
        r = t4.record_metrics(y[te], pred); r.update(fold=k, best_iteration=int(m.best_iteration_ or 300))
        rows.append(r); print(name, r, flush=True)
        g = pd.Series(m.booster_.feature_importance("gain"), index=names); imps.append(g / g.sum())
        d = s.iloc[te][["row_id", "app_id", "label"]].copy(); d["fold"] = k; d["proba"] = p.astype(np.float32); d["pred"] = pred
        preds.append(d)
    allp = pd.concat(preds, ignore_index=True)
    allp["correct"] = (allp["pred"] == (allp["label"] == "malware").astype(int)).astype(int)
    allp.drop(columns="correct").to_parquet(OUT / "ablation" / f"predictions_{name}.parquet", index=False)
    apps = t4.app_level(allp)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    imp.to_csv(OUT / "ablation" / f"importance_{name}.csv", header=["mean_gain_share"])
    mm = pd.DataFrame(rows)
    results[name] = dict(dropped=drop, n_features=len(names), per_fold=rows,
        f1_mean=float(mm.f1.mean()), f1_sd=float(mm.f1.std()),
        bal_acc_mean=float(mm.balanced_accuracy.mean()), bal_acc_sd=float(mm.balanced_accuracy.std()),
        app_vote_accuracy=float(apps.vote_correct.mean()),
        app_vote_by_class=apps.groupby("label").vote_correct.mean().to_dict(),
        app_correct_fraction_mean=float(apps.correct_frac.mean()),
        top_features=imp.head(10).round(4).to_dict())
    print(name, json.dumps({k: v for k, v in results[name].items() if k != "per_fold"}, indent=1), flush=True)
    del X
json.dump(results, open(OUT / "ablation" / "results.json", "w"), indent=1)
print("done")
