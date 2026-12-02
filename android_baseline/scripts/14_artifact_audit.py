"""Collection-artifact audit of the 92 default Android features (no training).

Asks how much of the app-disjoint score could come from how recordings were made rather than app behaviour.

1. Column audit (92 default features, i.e. 101 minus the 9 clock-like columns):
   a. near-constant columns: share of rows taken by the most common value (all sampled rows, float32 cache)
      and distinct values in a raw sample of apps;
   b. duplicate columns: byte-identical int64 columns in the raw sample, and near-copies (|Spearman| > 0.999
      between app medians);
   c. columns that only rise within a thread (from out/clock_profile.csv, series_monotone_frac);
   d. value type from raw int64 values (flag/enum, small count, large count, page-aligned, address-like,
      random 64-bit), to compare against the column name by hand.
2. List order: Spearman between each feature's per-app median and the app's position in its class's
   *_apk_list.txt, within each class. The two lists cannot be aligned in time, so this only shows drift
   within a class.
3. Boot timing (first_uptime_s: seconds from boot to the app's first sample, from 09_leakage_audit; class
   AUC 0.82, malware later):
   a. Spearman between each feature's per-app median and first_uptime_s, within each class (so the class
      difference itself does not create the correlation), plus each feature's class AUC;
   b. app vote accuracy of the stored app-disjoint predictions by uptime bin and class, a timing-balanced
      accuracy (per 1 s bin, the mean of benign and malware accuracy, weighted by the smaller class count,
      over bins with both classes), and accuracy within each class by uptime tercile. If a model leaned on
      timing, malware that starts as early as typical benign apps would be missed more often.
4. Process layout (found during the audit): ``mm_struct_mmap_base`` takes two values, 2**32 (a 32-bit
   process layout) and 2**39 (64-bit). Apps are 32-bit when at least 99% of their sampled rows have 2**32,
   64-bit when at most 1% do, otherwise mixed. Reports the layout by class, app vote accuracy in each
   layout x class cell, and the mean over the four cells (layout-balanced accuracy). Whether an app runs
   as a 32-bit process is a property of how it was built (likely its age), not of what it does.

    .venv/bin/python -I android_baseline/scripts/14_artifact_audit.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
DEST = OUT / "artifact_audit"
RAW_APPS_PER_CLASS = 100
PREDICTIONS = {
    "lightgbm_full": OUT / "default" / "app_level_group.csv",
    "lightgbm_K200": OUT / "transformer" / "K200" / "lightgbm_group_raw" / "app_level.csv",
    "rf_K200": OUT / "transformer" / "K200" / "rf_group_raw" / "app_level.csv",
    "transformer_log_K200": OUT / "transformer" / "K200" / "transformer_group_log" / "app_level.csv",
}


def default_features(feats):
    clock = json.loads((ROOT / "config" / "clock_features.json").read_text())
    drop = set(clock["tier1_timestamps"]) | set(clock["tier2_elapsed_time_accumulators"])
    keep = [i for i, f in enumerate(feats) if f not in drop]
    return keep, [feats[i] for i in keep]


def value_type(v):
    """Coarse type of an int64 column from its values."""
    v = v[~np.isnan(v)] if v.dtype.kind == "f" else v
    distinct = np.unique(v)
    big = np.abs(v).max()
    nonzero = v[v != 0]
    if len(distinct) <= 16:
        return "flag/enum"
    if big >= 2 ** 48 or v.min() < -(2 ** 31):
        return "random/64-bit"
    if len(nonzero) and np.median(np.abs(nonzero)) >= 1e9:
        return "address-like" if np.mean(nonzero % 4096 == 0) < 0.99 else "address-like, page-aligned"
    if len(nonzero) and np.mean(nonzero % 4096 == 0) > 0.99:
        return "page-aligned size"
    return "small count" if big < 1e4 else "large count"


def auc_strength(y, x):
    a = roc_auc_score(y, x)
    return float(max(a, 1 - a))


def main():
    warnings.filterwarnings("ignore", message="An input array is constant")
    if DEST.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {DEST}")
    s = pd.read_parquet(OUT / "sample_row_ids.parquet", columns=["app_id", "label"])
    feats = json.loads((OUT / "features.json").read_text())["features"]
    X = np.load(OUT / "cache" / "X.npy", mmap_mode="r")
    keep, names = default_features(feats)
    apps = pd.read_csv(OUT / "leakage_audit" / "apps_audit.csv",
                       usecols=["app_id", "label", "list_position", "first_uptime_s"])
    code = s.app_id.astype(pd.CategoricalDtype(apps.app_id)).cat.codes.to_numpy()
    assert (code >= 0).all()
    y_app = apps.label.eq("malware").to_numpy().astype(int)

    # 1a (top-value share on all rows) and per-app medians for 1b, 2 and 3a
    top_share, medians = {}, {}
    for j, name in zip(keep, names):
        col = np.asarray(X[:, j])
        _, counts = np.unique(col, return_counts=True)
        top_share[name] = float(counts.max() / len(col))
        medians[name] = pd.Series(col).groupby(code).median().reindex(range(len(apps))).to_numpy()
        print(f"column {name}", flush=True)
    med = pd.DataFrame(medians)

    # raw int64 sample for distinct values, exact duplicates and value types
    rng = np.random.default_rng(0)
    raw = []
    for label in ("benign", "malware"):
        chosen = rng.choice(apps.app_id[apps.label == label].to_numpy(), RAW_APPS_PER_CLASS, replace=False)
        raw += [pd.read_parquet(OUT / "parquet" / label / f"{a}.parquet", columns=names) for a in sorted(chosen)]
    raw = pd.concat(raw, ignore_index=True)
    groups = {}
    for name in names:
        groups.setdefault(raw[name].to_numpy().tobytes(), []).append(name)
    duplicates = [g for g in groups.values() if len(g) > 1]

    profile = pd.read_csv(OUT / "clock_profile.csv").set_index("feature")
    rho_med = med.rank().corr()
    table = []
    for name in names:
        v = raw[name].to_numpy()
        near = [o for o in names if o != name and abs(rho_med.loc[name, o]) > 0.999]
        row = dict(feature=name, top_value_share=top_share[name], distinct_in_raw_sample=int(len(np.unique(v))),
                   raw_min=int(v.min()), raw_median=float(np.median(v)), raw_max=int(v.max()),
                   value_type=value_type(v), exact_duplicate_of=";".join(next(g for g in duplicates if name in g)
                                                                         if any(name in g for g in duplicates) else []),
                   near_copy_by_app_median=";".join(near),
                   series_monotone_frac=float(profile.loc[name, "series_monotone_frac"]),
                   class_auc_app_median=auc_strength(y_app, np.nan_to_num(med[name].to_numpy())))
        for label, part in apps.groupby("label"):
            idx = part.index.to_numpy()
            row[f"rho_list_position_{label}"] = float(spearmanr(part.list_position, med[name].iloc[idx]).statistic)
            row[f"rho_uptime_{label}"] = float(spearmanr(part.first_uptime_s, med[name].iloc[idx]).statistic)
        table.append(row)
    table = pd.DataFrame(table)

    # 3b: accuracy by boot-timing bin
    t = apps.first_uptime_s
    apps["uptime_bin"] = np.floor(t.clip(upper=48)).astype(int)
    apps["uptime_tercile_in_class"] = apps.groupby("label").first_uptime_s.transform(
        lambda x: pd.qcut(x, 3, labels=["early", "middle", "late"])).astype(str)
    timing = {}
    bins = []
    for model, path in PREDICTIONS.items():
        if not path.is_file():
            continue
        p = apps.merge(pd.read_csv(path, usecols=["app_id", "vote_correct"]), on="app_id", validate="one_to_one")
        per_bin = p.groupby(["uptime_bin", "label"]).vote_correct.agg(["size", "mean"]).unstack("label")
        both = per_bin.dropna()
        weight = both[("size", "benign")].clip(upper=both[("size", "malware")])
        balanced = (both[("mean", "benign")] + both[("mean", "malware")]) / 2
        overall_balanced = p.groupby("label").vote_correct.mean().mean()
        timing[model] = {
            "app_vote_accuracy": float(p.vote_correct.mean()),
            "balanced_accuracy_overall": float(overall_balanced),
            "timing_balanced_accuracy": float(np.average(balanced, weights=weight)),
            "bins_with_both_classes": int(len(both)), "apps_in_those_bins": int(both[["size"]].sum().sum()),
            "accuracy_by_class_and_uptime_tercile": {
                f"{l}|{q}": float(g.vote_correct.mean()) for (l, q), g in p.groupby(["label", "uptime_tercile_in_class"])},
        }
        flat = per_bin.copy()
        flat.columns = [f"{a}_{b}" for a, b in flat.columns]
        bins.append(flat.assign(model=model).reset_index())

    # 4: 32-bit vs 64-bit process layout
    base = np.asarray(X[:, feats.index("mm_struct_mmap_base")]).astype(np.float64)
    share32 = pd.Series(base == 2.0 ** 32).groupby(code).mean().reindex(range(len(apps))).to_numpy()
    apps["layout"] = np.where(share32 >= 0.99, "32-bit", np.where(share32 <= 0.01, "64-bit", "mixed"))
    layout = {"apps_by_class": {f"{l}|{k}": int(n) for (l, k), n in apps.groupby(["label", "layout"]).size().items()},
              "class_auc_of_32bit_row_share": auc_strength(y_app, share32)}
    for model, path in PREDICTIONS.items():
        if not path.is_file():
            continue
        p = apps.merge(pd.read_csv(path, usecols=["app_id", "vote_correct"]), on="app_id", validate="one_to_one")
        cells = p[p.layout != "mixed"].groupby(["layout", "label"]).vote_correct.mean()
        layout[model] = {"accuracy_by_layout_and_class": {f"{k}|{l}": float(v) for (k, l), v in cells.items()},
                         "layout_balanced_accuracy": float(cells.mean()),
                         "app_vote_accuracy": float(p.vote_correct.mean())}

    summary = {
        "features": len(names),
        "near_constant_top_share_ge_0.99": table.loc[table.top_value_share >= 0.99, "feature"].tolist(),
        "exact_duplicate_groups_in_raw_sample": duplicates,
        "rising_in_ge_90pct_of_thread_series": table.loc[table.series_monotone_frac >= 0.9, "feature"].tolist(),
        "value_type_counts": table.value_type.value_counts().to_dict(),
        "list_position_abs_rho_ge_0.2_in_either_class": table.loc[
            (table[["rho_list_position_benign", "rho_list_position_malware"]].abs() >= 0.2).any(axis=1), "feature"].tolist(),
        "uptime_abs_rho_ge_0.3_in_both_classes": table.loc[
            (table[["rho_uptime_benign", "rho_uptime_malware"]].abs() >= 0.3).all(axis=1), "feature"].tolist(),
        "first_uptime_quantiles": apps.groupby("label").first_uptime_s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
                                       .round(2).unstack().to_dict("index"),
        "timing": timing,
        "process_layout": layout,
        "raw_sample": f"{RAW_APPS_PER_CLASS} apps per class, all rows, seed 0 ({len(raw)} rows)",
    }
    DEST.mkdir(parents=True)
    table.sort_values("class_auc_app_median", ascending=False).to_csv(DEST / "columns.csv", index=False)
    pd.concat(bins).to_csv(DEST / "accuracy_by_uptime_bin.csv", index=False)
    apps[["app_id", "label", "first_uptime_s", "uptime_tercile_in_class", "layout"]].to_csv(DEST / "apps.csv", index=False)
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
