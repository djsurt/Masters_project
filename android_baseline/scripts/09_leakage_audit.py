"""Leakage audit for the Android PCB dataset: what identifiers exist, whether same-prefix apps
(likely repackaged variants or one family) sit on both sides of the app-disjoint folds, and whether
recordings share a clock across apps (no training).

1. Identifiers. app_id is the package name (from the CSV file name). group_key is the SHA-256 of the
   recording CSV, not of the APK. The zips' *_apk_list.txt files list only CSV names.
2. Package-prefix groups: apps whose first two package components match (case-insensitive). For each
   app, count same-label same-prefix apps in other folds of out/default/folds_group.json (i.e. present
   in its training data), and compare the default LightGBM app-vote accuracy with and without such a
   sibling.
3. Recording clock: per app, the smallest task_struct_cpuset_slab_spread_rotor (looks like ns since
   boot) and smallest pid, their class AUC, and their rank correlation with *_apk_list.txt order.

    .venv/bin/python -I android_baseline/scripts/09_leakage_audit.py
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
DATA = ROOT.parent / "android_documented_dataset" / "dataset"
ZIPS = {"benign": ("benign_pcb_dataset_1612.zip", "benign_apk_list.txt"),
        "malware": ("malware_pcb_dataset_2623.zip", "malware_apk_list.txt")}
UPTIME = "task_struct_cpuset_slab_spread_rotor"


def list_order(label):
    archive, member = ZIPS[label]
    with zipfile.ZipFile(DATA / archive) as z:
        names = z.read(member).decode().split()
    return {name.removesuffix(".csv"): i for i, name in enumerate(names)}


def auc_strength(y, x):
    a = roc_auc_score(y, x)
    return float(max(a, 1 - a))


def main():
    out = OUT / "leakage_audit"
    if out.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {out}")
    apps = pd.read_csv(OUT / "apps.csv")
    folds = json.loads((OUT / "default" / "folds_group.json").read_text())
    apps["fold"] = apps.app_id.map({a: f["fold"] for f in folds for a in f["test_apps"]})
    apps["prefix"] = apps.app_id.str.split(".").str[:2].str.join(".").str.lower()
    votes = pd.read_csv(OUT / "default" / "app_level_group.csv")[["app_id", "vote_correct", "correct_frac"]]
    apps = apps.merge(votes, on="app_id", validate="one_to_one")

    key = ["prefix", "label"]
    per_fold = apps.groupby(key + ["fold"]).size().rename("same_fold").reset_index()
    total = apps.groupby(key).size().rename("group_size").reset_index()
    apps = apps.merge(total, on=key).merge(per_fold, on=key + ["fold"])
    apps["siblings_in_training"] = apps.group_size - apps.same_fold
    apps["has_sibling_in_training"] = apps.siblings_in_training > 0

    groups = apps.groupby("prefix").agg(apps=("app_id", "size"), malware=("label", lambda s: int((s == "malware").sum())),
                                        folds=("fold", "nunique"), vote_accuracy=("vote_correct", "mean"))
    groups = groups[groups.apps >= 2].sort_values("apps", ascending=False)
    sibling = apps.groupby(["label", "has_sibling_in_training"]).agg(
        apps=("app_id", "size"), vote_accuracy=("vote_correct", "mean"), row_accuracy=("correct_frac", "mean"))

    clock = []
    for label in ("benign", "malware"):
        order = list_order(label)
        for path in sorted((OUT / "parquet" / label).glob("*.parquet")):
            t = pq.read_table(path, columns=[UPTIME, "pid"]).to_pandas()
            clock.append({"app_id": path.stem, "list_position": order.get(path.stem, np.nan),
                          "first_uptime_s": float(t[UPTIME].min()) / 1e9, "min_pid": int(t.pid.min())})
    apps = apps.merge(pd.DataFrame(clock), on="app_id", validate="one_to_one")
    y = apps.label.eq("malware").astype(int)

    summary = {
        "apps": int(len(apps)),
        "prefix_groups_with_2plus_apps": int(len(groups)), "apps_in_such_groups": int(groups.apps.sum()),
        "single_label_malware_groups_5plus": groups[(groups.malware == groups.apps) & (groups.apps >= 5)].index.tolist(),
        "sibling_effect": {f"{l}|{s}": r for (l, s), r in sibling.round(4).to_dict("index").items()},
        "first_uptime_s_quantiles": apps.groupby("label").first_uptime_s.quantile([0.05, 0.5, 0.95]).round(1).unstack().to_dict("index"),
        "first_uptime_label_auc_strength": auc_strength(y, apps.first_uptime_s),
        "min_pid_quantiles": apps.groupby("label").min_pid.quantile([0.05, 0.5, 0.95]).unstack().to_dict("index"),
        "min_pid_label_auc_strength": auc_strength(y, apps.min_pid),
        "spearman_list_position_vs_first_uptime": {
            l: float(spearmanr(g.list_position, g.first_uptime_s)[0]) for l, g in apps.groupby("label")},
    }
    out.mkdir(parents=True)
    groups.to_csv(out / "prefix_groups.csv")
    apps.drop(columns=["same_fold"]).to_csv(out / "apps_audit.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(groups.head(15).to_string())
    print(sibling.round(4).to_string())
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
