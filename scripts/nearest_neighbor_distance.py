"""Measure how close each test row is to the training set under the row, temporal, and hash splits.

For every test row this records:
  d_same   distance to the nearest training row from the SAME hash (inf if the hash is not in training)
  d_other  distance to the nearest training row from any OTHER hash
  d_nn     min(d_same, d_other): the overall nearest training row, as 1-NN would see it
  nn_same_hash       the overall nearest training row comes from the same hash (d_same <= d_other)
  other_label_match  the nearest other-hash row has the same label (lookup that cannot use the identity)

Distances are Euclidean on Min-Max features fitted on training rows only, as in the training
pipeline. ``millisecond`` is excluded under every split so the distance reflects process
features, not position in the time counter. Row and hash splits reuse the saved Transformer
split.csv files so the analysis covers exactly the evaluated partitions.

    python scripts/nearest_neighbor_distance.py --output runs/nn_distance
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from malware_detection.pytorch.data import TIME_COLUMN, prepare_data  # noqa: E402


def nearest(train_x, query_x):
    """Distance and index of each query row's nearest training row (exact, brute force)."""
    search = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean").fit(train_x)
    distance, index = search.kneighbors(query_x)
    return distance[:, 0], index[:, 0]


def test_row_distances(parts):
    """Per-test-row distances to same-hash and other-hash training rows."""
    train, test = parts["train"], parts["test"]
    d_same = np.full(len(test["y"]), np.inf)
    d_other = np.empty(len(test["y"]))
    other_label = np.empty(len(test["y"]))
    for identifier in np.unique(test["hashes"]):
        query = test["hashes"] == identifier
        same = train["hashes"] == identifier
        if same.any():
            d_same[query] = nearest(train["x"][same], test["x"][query])[0]
        distance, index = nearest(train["x"][~same], test["x"][query])
        d_other[query] = distance
        other_label[query] = train["y"][~same][index]
    return pd.DataFrame({
        "source_row": test["rows"], "hash": test["hashes"], "label": test["y"].astype(int),
        "d_same": d_same, "d_other": d_other, "d_nn": np.minimum(d_same, d_other),
        "nn_same_hash": d_same <= d_other, "other_label_match": other_label == test["y"],
    })


def summarize(rows, split, seed):
    d = rows["d_nn"]
    # When the nearest row is from the same hash, its label is necessarily correct (one label per hash).
    nn_label_match = np.where(rows["nn_same_hash"], True, rows["other_label_match"])
    return {
        "split": split, "seed": seed, "test_rows": len(rows), "test_hashes": int(rows["hash"].nunique()),
        "d_nn_median": float(d.median()), "d_nn_mean": float(d.mean()),
        "d_nn_p90": float(d.quantile(0.9)), "d_nn_p99": float(d.quantile(0.99)),
        "frac_exact_copy_in_train": float((d == 0).mean()),
        "frac_nn_same_hash": float(rows["nn_same_hash"].mean()),
        "frac_nn_label_match": float(nn_label_match.mean()),
        "frac_other_hash_label_match": float(rows["other_label_match"].mean()),
        "d_other_median": float(rows["d_other"].median()),
    }


def drop_time(parts, features):
    """Remove the scaled millisecond column. Min-Max scales columns independently, so this
    equals scaling without it."""
    if TIME_COLUMN not in features:
        return parts
    keep = [i for i, name in enumerate(features) if name != TIME_COLUMN]
    return {name: {**p, "x": p["x"][:, keep]} for name, p in parts.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "Malware dataset.csv")
    parser.add_argument("--reference-root", type=Path, default=ROOT / "runpod-results" / "runs",
                        help="Folder holding paper_row_five/ and paper_hash_five/ seed_N/split.csv files.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--splits", nargs="+", choices=["row", "temporal", "hash"], default=["row", "temporal", "hash"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists; refusing to overwrite: {args.output}")

    summaries, per_row = [], []
    for split in args.splits:
        # The temporal split is deterministic, so it is measured once rather than per seed.
        for seed in ([None] if split == "temporal" else args.seeds):
            split_file = None if split == "temporal" else args.reference_root / f"paper_{split}_five/seed_{seed}/split.csv"
            parts, _, features = prepare_data(args.csv, split, seed if seed is not None else 0, split_file)
            rows = test_row_distances(drop_time(parts, features))
            summaries.append(summarize(rows, split, seed))
            per_row.append(rows.assign(split=split, seed=seed))
            print(json.dumps(summaries[-1]), flush=True)

    args.output.mkdir(parents=True)
    pd.DataFrame(summaries).to_csv(args.output / "summary.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    pd.concat(per_row, ignore_index=True).to_csv(args.output / "per_row.csv.gz", index=False)
    print(f"Saved summary and per-row distances to {args.output}")


if __name__ == "__main__":
    main()
