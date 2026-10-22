"""Grouped-split LightGBM on feature subsets only (clock-like columns excluded from both).

(a) address_like_mm: mm_struct_* columns whose p99 >= 1e11 in out/clock_profile.csv (memory addresses).
(b) behavioral: CPU-time, fault, context-switch and I/O counters, chosen by name; values were checked in
    clock_profile.csv (small scale, rising with activity).
"""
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

prof = pd.read_csv(OUT / "clock_profile.csv")
cfg = json.loads((ROOT / "config" / "clock_features.json").read_text())
clock = set(cfg["tier1_timestamps"] + cfg["tier2_elapsed_time_accumulators"])
address = sorted(prof[prof.feature.str.startswith("mm_struct_") & (prof.p99 >= 1e11)].feature)
behavioral = [
    # CPU time
    "task_struct_utime", "task_struct_utimescaled", "task_struct_stime", "task_struct_gtime",
    "signal_struct_utime", "signal_struct_stime", "signal_struct_gtime", "signal_struct_cgtime",
    # page faults
    "task_struct_min_flt", "task_struct_maj_flt", "signal_struct_min_flt", "signal_struct_maj_flt",
    "signal_struct_cmin_flt", "signal_struct_cmaj_flt",
    # context switches / scheduling count
    "task_struct_nvcsw", "task_struct_nivcsw", "signal_struct_nvcsw", "signal_struct_nivcsw",
    "signal_struct_cnvcsw", "signal_struct_cnivcsw", "sched_info_pcount",
    # block I/O
    "signal_struct_inblock", "signal_struct_oublock", "signal_struct_cinblock", "signal_struct_coublock"]
subsets = {"a_address_like_mm": address, "b_behavioral": behavioral}

s, feats, Xall = t4.load_sample()
assert all(f in feats for v in subsets.values() for f in v) and not (clock & set(address + behavioral))
y = (s["label"] == "malware").to_numpy().astype(int)
gk = s["group_key"].to_numpy()
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=t4.SEED).split(np.zeros(len(y)), y, gk))
(OUT / "ablation").mkdir(exist_ok=True)
results = {}
for name, cols in subsets.items():
    X = np.ascontiguousarray(Xall[:, [feats.index(f) for f in cols]])
    rows, imps, preds = [], [], []
    for k, (tr, te) in enumerate(folds):
        a, b = next(StratifiedGroupKFold(10, shuffle=True, random_state=t4.SEED + 1).split(np.zeros(len(tr)), y[tr], gk[tr]))
        m, p = t4.fit_predict(X, y, tr[a], tr[b], te)
        pred = (p >= 0.5).astype(int)
        r = t4.record_metrics(y[te], pred); r.update(fold=k, best_iteration=int(m.best_iteration_ or 300))
        rows.append(r); print(name, r, flush=True)
        g = pd.Series(m.booster_.feature_importance("gain"), index=cols); imps.append(g / g.sum())
        d = s.iloc[te][["row_id", "app_id", "label"]].copy(); d["fold"] = k; d["proba"] = p.astype(np.float32); d["pred"] = pred
        preds.append(d)
    allp = pd.concat(preds, ignore_index=True)
    allp["correct"] = (allp["pred"] == (allp["label"] == "malware").astype(int)).astype(int)
    allp.drop(columns="correct").to_parquet(OUT / "ablation" / f"predictions_{name}.parquet", index=False)
    apps = t4.app_level(allp); apps.to_csv(OUT / "ablation" / f"app_level_{name}.csv", index=False)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    imp.to_csv(OUT / "ablation" / f"importance_{name}.csv", header=["mean_gain_share"])
    mm = pd.DataFrame(rows)
    results[name] = dict(columns=cols, n_features=len(cols), per_fold=rows,
        f1_mean=float(mm.f1.mean()), f1_sd=float(mm.f1.std()),
        bal_acc_mean=float(mm.balanced_accuracy.mean()), bal_acc_sd=float(mm.balanced_accuracy.std()),
        app_vote_accuracy=float(apps.vote_correct.mean()), app_vote_by_class=apps.groupby("label").vote_correct.mean().to_dict(),
        app_correct_fraction_mean=float(apps.correct_frac.mean()), top_features=imp.head(8).round(4).to_dict())
    print(name, json.dumps({k: v for k, v in results[name].items() if k not in ("per_fold", "columns")}, indent=1), flush=True)
    del X
json.dump(results, open(OUT / "ablation" / "results_subsets.json", "w"), indent=1)
print("done")
