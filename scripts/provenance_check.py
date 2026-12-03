"""Is the Kaggle dataset drawn from the Android PCB dataset (or the same recordings)? No training.

1. Shared apps: Kaggle benign "hashes" that are APK names, matched to Android app ids (exact, and by
   first-two-component prefix).
2. Same-app values: for apps present in both, the share of Kaggle's distinctive values (> 1e5) that occur
   anywhere in the Android recording of the same app (raw int64 parquet, all rows and columns).
3. Global values: share of Kaggle's informative values in [1e5, 2**24) found anywhere in the Android sample
   (float32 cache, exact for integers below 2**24), against controls shifted by +7 and -13. Equal shares
   mean the hits are chance coincidences in a large value pool, not shared rows.
4. Columns: for every informative Kaggle column, the same-named Android column(s) and the Android column with
   the closest distribution (mean absolute difference of signed log10 quantiles 5/25/50/75/95 on a
   500,000-row sample), as the feature mapping a cross-dataset test would need.
5. Kernel constants: Kaggle `lock` (0xBF000000, 32-bit ARM TASK_SIZE) and the Android mmap_base values.

Kernel field history is documented in docs/RESEARCH_LOG.md (2026-12-02), not computed here.

    .venv/bin/python scripts/provenance_check.py --output runs/provenance
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "data" / "Malware dataset.csv"
ANDROID = ROOT / "android_baseline" / "out"
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def signed_log_quantiles(v):
    q = np.quantile(np.asarray(v, dtype=np.float64), QUANTILES)
    return np.sign(q) * np.log10(1 + np.abs(q))


def short(name):
    return name.replace("task_struct_", "ts.").replace("mm_struct_", "mm.").replace("signal_struct_", "sig.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        sys.exit(f"Output exists; choose a new folder: {args.output}")

    k = pd.read_csv(KAGGLE)
    columns = [c for c in k.columns if c not in ("hash", "classification", "millisecond")]
    informative = [c for c in columns if k[c].nunique() > 1]
    apps = pd.read_csv(ANDROID / "apps.csv", usecols=["app_id", "label"])
    feats = json.loads((ANDROID / "features.json").read_text())["features"]
    X = np.load(ANDROID / "cache" / "X.npy", mmap_mode="r")
    summary = {}

    # 1. shared apps
    packages = sorted(h.removesuffix(".apk") for h in k.hash.unique() if h.endswith(".apk"))
    android_ids = set(apps.app_id)
    prefix = lambda p: ".".join(p.lower().split(".")[:2])
    android_prefixes = set(apps.app_id.map(prefix))
    shared = [p for p in packages if p in android_ids]
    summary["kaggle_named_apps"] = len(packages)
    summary["exact_package_matches"] = shared
    summary["prefix_matches"] = [p for p in packages if prefix(p) in android_prefixes]

    # 2. same-app values
    same_app = {}
    for package in shared:
        label = apps.set_index("app_id").label[package]
        raw = pd.read_parquet(ANDROID / "parquet" / label / f"{package}.parquet").select_dtypes("number")
        pool = np.unique(raw.to_numpy().ravel())
        values = np.unique(k.loc[k.hash == f"{package}.apk", columns].to_numpy().ravel())
        distinctive = values[values > 1e5]
        same_app[package] = {"android_label": label, "kaggle_distinctive_values": int(len(distinctive)),
                             "found_in_android_recording": int(np.isin(distinctive, pool).sum())}
    summary["same_app_values"] = same_app

    # 3. global value search with shifted controls
    values = np.unique(k[informative].to_numpy().ravel())
    values = values[(values >= 1e5) & (values < 2 ** 24)].astype(np.float64)
    pool = np.unique(np.concatenate([np.unique(np.asarray(X[:, j])) for j in range(X.shape[1])]).astype(np.float64))
    summary["global_value_search"] = {
        "kaggle_values": int(len(values)), "android_distinct_values": int(len(pool)),
        "share_found": float(np.isin(values, pool).mean()),
        "control_plus7": float(np.isin(values + 7, pool).mean()),
        "control_minus13": float(np.isin(values - 13, pool).mean())}

    # 4. column correspondence
    rows = np.sort(np.random.default_rng(0).choice(X.shape[0], 500_000, replace=False))
    sample = np.asarray(X[rows]).astype(np.float64)
    android_q = {f: signed_log_quantiles(sample[:, j]) for j, f in enumerate(feats)}
    table = []
    for c in informative:
        q = signed_log_quantiles(k[c])
        distance = {f: float(np.abs(q - a).mean()) for f, a in android_q.items()}
        closest = min(distance, key=distance.get)
        same = [f for f in feats if f.split("_struct_", 1)[-1] == c]
        table.append(dict(kaggle_column=c, kaggle_median=float(k[c].median()),
                          same_name=";".join(map(short, same)) or "",
                          same_name_median=";".join(f"{np.median(sample[:, feats.index(f)]):.4g}" for f in same),
                          same_name_distance=";".join(f"{distance[f]:.2f}" for f in same),
                          closest_android=short(closest), closest_median=float(np.median(sample[:, feats.index(closest)])),
                          closest_distance=round(distance[closest], 3)))
    table = pd.DataFrame(table)

    # 5. kernel constants
    base = np.unique(np.asarray(X[:, feats.index("mm_struct_mmap_base")]).astype(np.int64))
    summary["kernel_constants"] = {
        "kaggle_lock_values": sorted(int(v) for v in k["lock"].unique()),
        "kaggle_lock_hex": [hex(int(v)) for v in k["lock"].unique()],
        "kaggle_prio_range_hex": [hex(int(k.prio.min())), hex(int(k.prio.max()))],
        "android_mmap_base_values": [int(v) for v in base],
        "android_0xBF000000_present": bool(np.isin(3204448256.0, pool))}

    args.output.mkdir(parents=True)
    table.to_csv(args.output / "column_correspondence.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(table.to_string())


if __name__ == "__main__":
    main()
