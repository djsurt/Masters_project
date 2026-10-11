"""Audit the ten saved Transformer runs and recompute the report's statistics.

Uses only the Python standard library; does not load model/pickle files or train.
Run from any directory: python scripts/summarize_reproduction.py
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"benign": 0, "malware": 1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(actual, expected, context):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f"{context}: recomputed {actual}, saved {expected}")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def score_class(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1-score": f1,
            "support": tp + fn}


def audit_dataset(path):
    rows = read_csv(path)
    features = [key for key in rows[0]
                if key not in {"hash", "classification", "classification_numeric"}]
    require(len(features) == 33, "Expected 33 numeric predictors")
    hashes = defaultdict(list)
    unique_records = set()
    for row in rows:
        require(row["hash"] and row["classification"] in LABELS, "Invalid hash/label")
        require(all(math.isfinite(float(row[key])) for key in features),
                "Missing or non-finite numeric value")
        unique_records.add(tuple(row.values()))
        hashes[row["hash"]].append(row["classification"])
    require(all(len(set(values)) == 1 for values in hashes.values()),
            "A hash has multiple labels")
    return rows, {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(rows), "features": features,
        "duplicate_rows": len(rows) - len(unique_records),
        "missing_or_nonfinite_values": 0,
        "labels": dict(Counter(row["classification"] for row in rows)),
        "hashes": len(hashes),
        "hash_labels": dict(Counter(values[0] for values in hashes.values())),
        "rows_per_hash": sorted(set(map(len, hashes.values()))),
    }


def audit_run(run, data, strategy, seed):
    config = json.loads((run / "config.json").read_text())
    require(config["architecture"] == "paper" and config["split"] == strategy
            and config["seed"] == seed, f"Unexpected configuration: {run}")
    expected_features = [key for key in data[0]
                         if key not in {"hash", "classification", "classification_numeric"}]
    require(config["feature_columns"] == expected_features, "Feature order mismatch")
    partitions = {key: {} for key in ("train", "validation", "test")}
    seen = set()
    for row in read_csv(run / "split.csv"):
        index = int(row["source_row"])
        require(index not in seen and 0 <= index < len(data), "Invalid split row")
        seen.add(index)
        require(row["hash"] == data[index]["hash"], "Split hash/source mismatch")
        partitions[row["partition"]][index] = row["hash"]
    require(seen == set(range(len(data))), "Partitions do not cover local dataset")
    sizes = {name: len(part) for name, part in partitions.items()}
    require(sizes == {"train": 64000, "validation": 16000, "test": 20000},
            f"Unexpected partition sizes: {sizes}")
    hash_sets = {name: set(part.values()) for name, part in partitions.items()}
    overlap = {f"{a}/{b}": len(hash_sets[a] & hash_sets[b])
               for a, b in (("train", "validation"), ("train", "test"),
                            ("validation", "test"))}
    require(all(count == (100 if strategy == "row" else 0)
                for count in overlap.values()), "Unexpected cross-partition hash overlap")
    partition_labels = {
        name: dict(Counter(data[i]["classification"] for i in part))
        for name, part in partitions.items()
    }
    for name, labels in partition_labels.items():
        require(labels == {"benign": sizes[name] // 2, "malware": sizes[name] // 2},
                "A partition is not balanced")
    predictions = read_csv(run / "predictions.csv")
    predicted_rows = set()
    matrix = [[0, 0], [0, 0]]
    for row in predictions:
        index = int(row["source_row"])
        require(index not in predicted_rows and index in partitions["test"],
                "Duplicate/non-test prediction row")
        predicted_rows.add(index)
        label, prediction = int(row["label"]), int(row["prediction"])
        probability = float(row["malware_probability"])
        require(row["hash"] == data[index]["hash"]
                and label == LABELS[data[index]["classification"]],
                "Prediction source hash/label mismatch")
        require(0 <= probability <= 1 and prediction == int(probability >= 0.5),
                "Invalid probability/thresholded prediction")
        matrix[label][prediction] += 1
    require(predicted_rows == set(partitions["test"]), "Missing test predictions")
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    classes = {"benign": score_class(tn, fn, fp), "malware": score_class(tp, fp, fn)}
    accuracy = (tn + tp) / len(predictions)
    saved = json.loads((run / "metrics.json").read_text())
    require(saved["confusion_matrix"] == matrix, "Confusion matrix mismatch")
    require(saved["threshold"] == 0.5 and saved["unit"] == "row"
            and saved["split"] == strategy, "Unexpected saved evaluation protocol")
    report = saved["classification_report"]
    for name, values in classes.items():
        for metric, value in values.items():
            near(value, report[name][metric], f"{run}/{name}/{metric}")
    near(accuracy, report["accuracy"], f"{run}/accuracy")
    for name in ("macro avg", "weighted avg"):
        for metric in ("precision", "recall", "f1-score"):
            near(statistics.mean(c[metric] for c in classes.values()), report[name][metric],
                 f"{run}/{name}/{metric}")
        near(len(predictions), report[name]["support"], f"{run}/{name}/support")
    history = read_csv(run / "history.csv")
    best = min(history, key=lambda row: float(row["val_loss"]))
    return {
        "seed": seed, "accuracy": accuracy,
        "malware_precision": classes["malware"]["precision"],
        "malware_recall": classes["malware"]["recall"],
        "malware_f1": classes["malware"]["f1-score"],
        "macro_f1": statistics.mean(c["f1-score"] for c in classes.values()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "epochs_completed": len(history), "best_epoch": int(best["epoch"]) + 1,
        "partition_rows": sizes, "partition_labels": partition_labels,
        "partition_hashes": {key: len(value) for key, value in hash_sets.items()},
        "pairwise_hash_overlap": overlap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "Malware dataset.csv")
    parser.add_argument("--runs", type=Path, default=ROOT / "runpod-results" / "runs")
    args = parser.parse_args()
    data, dataset = audit_dataset(args.csv)
    experiments = {}
    for strategy in ("row", "hash"):
        directory = args.runs / f"paper_{strategy}_five"
        runs = [audit_run(directory / f"seed_{seed}", data, strategy, seed)
                for seed in range(42, 47)]
        summary = {
            metric: {"mean": statistics.mean(run[metric] for run in runs),
                     "sample_sd": statistics.stdev(run[metric] for run in runs)}
            for metric in ("accuracy", "malware_precision", "malware_recall",
                           "malware_f1", "macro_f1")
        }
        saved = json.loads((directory / "summary.json").read_text())
        near(summary["malware_f1"]["mean"], saved["malware_f1_mean"], "summary F1")
        near(summary["malware_f1"]["sample_sd"], saved["malware_f1_sample_std"], "summary SD")
        near(summary["accuracy"]["mean"], saved["accuracy_mean"], "summary accuracy")
        for actual, expected in zip(runs, saved["results"], strict=True):
            for key, value in expected.items():
                near(actual[key], value, f"summary run {actual['seed']}/{key}")
        experiments[strategy] = {"summary": summary, "runs": runs}
    print(json.dumps({"dataset": dataset, "experiments": experiments,
                      "row_minus_hash_f1": experiments["row"]["summary"]["malware_f1"]["mean"]
                      - experiments["hash"]["summary"]["malware_f1"]["mean"]}, indent=2))


if __name__ == "__main__":
    main()
