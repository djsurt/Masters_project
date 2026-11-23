"""Grouped (program-disjoint) cross-validation in which every program is tested exactly once per repeat.

The five random hash splits in REPRODUCTION_RESULTS.md each test only 20 of the 100 programs, and
programs can recur across seeds. Here each repeat is a stratified 5-fold split of the 100 programs
(10 malware + 10 benign test programs per fold). Within each fold, 16 of the 80 remaining programs are
held out for validation (used only for Transformer early stopping), leaving 64 for training, the same
proportions as the hash split.

    python scripts/grouped_cv.py splits --repeats 3 --output runs/grouped_cv
    python scripts/grouped_cv.py run --root runs/grouped_cv --models rf knn transformer
    python scripts/grouped_cv.py summarize --root runs/grouped_cv

Feature ablation on the same folds (models go to a new root; splits are read from the original):

    python scripts/grouped_cv.py run --root runs/grouped_cv_clean --splits runs/grouped_cv/splits \
        --models rf knn transformer --drop-features static_prio usage_counter ...
    python scripts/grouped_cv.py summarize --root runs/grouped_cv_clean

Program-level results use a majority vote over all of a program's rows (every row of a test program is
in the test fold): a program counts as correct when more than half of its rows are classified correctly. Confidence intervals resample whole
programs (cluster bootstrap), because rows from one program are not independent.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "Malware dataset.csv"
COMMANDS = {
    "rf": ["-m", "malware_detection.baselines.train", "--model", "rf", "--n-jobs", "-1"],
    "knn": ["-m", "malware_detection.baselines.train", "--model", "knn", "--n-jobs", "-1"],
    "gb": ["-m", "malware_detection.baselines.train", "--model", "gb"],
    "svm": ["-m", "malware_detection.baselines.train", "--model", "svm"],
    "cnn": ["-m", "malware_detection.baselines.train", "--model", "cnn", "--device", "cpu"],
    "lstm": ["-m", "malware_detection.baselines.train", "--model", "lstm", "--device", "cpu"],
    "transformer": ["-m", "malware_detection.pytorch.train", "--device", "cpu"],
}


def make_folds(df, repeats, folds=5, validation_programs=16):
    """Yield (repeat, fold, seed, assignments) with every program tested once per repeat."""
    programs = df.drop_duplicates("hash")[["hash", "classification"]].reset_index(drop=True)
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=repeat)
        for fold, (rest, test) in enumerate(splitter.split(programs, programs.classification, programs.hash)):
            seed = 42 + folds * repeat + fold
            remaining = programs.iloc[rest]
            train, validation = train_test_split(remaining, test_size=validation_programs, random_state=seed,
                                                 stratify=remaining.classification)
            partition = pd.Series("train", index=programs.hash)
            partition[validation.hash] = "validation"
            partition[programs.iloc[test].hash] = "test"
            assignments = pd.DataFrame({"source_row": df.index, "hash": df.hash,
                                        "partition": df.hash.map(partition).to_numpy()})
            order = {"train": 0, "validation": 1, "test": 2}
            assignments = assignments.sort_values("partition", key=lambda s: s.map(order), kind="mergesort")
            yield repeat, fold, seed, assignments


def cmd_splits(args):
    if args.output.exists():
        sys.exit(f"Output already exists; refusing to overwrite: {args.output}")
    df = pd.read_csv(args.csv)
    for repeat, fold, seed, assignments in make_folds(df, args.repeats):
        folder = args.output / "splits" / f"rep{repeat}_fold{fold}"
        folder.mkdir(parents=True)
        assignments.to_csv(folder / "split.csv", index=False)
        (folder / "fold.json").write_text(json.dumps({"repeat": repeat, "fold": fold, "seed": seed}) + "\n")
    print(f"Wrote {args.repeats * 5} fold splits to {args.output / 'splits'}")


def cmd_run(args):
    splits = args.splits or args.root / "splits"
    args.root.mkdir(parents=True, exist_ok=True)
    settings = args.root / "run_settings.json"
    current = {"splits": str(splits), "drop_features": sorted(args.drop_features)}
    if settings.is_file() and json.loads(settings.read_text()) != current:
        sys.exit(f"{settings} records different splits or dropped features; use a new --root.")
    settings.write_text(json.dumps(current, indent=2) + "\n")
    for folder in sorted(splits.iterdir()):
        info = json.loads((folder / "fold.json").read_text())
        for model in args.models:
            output = args.root / "models" / model / folder.name
            if (output / "metrics.json").is_file():
                continue
            if output.exists():
                sys.exit(f"Incomplete earlier run; inspect and delete it first: {output}")
            command = [sys.executable, *COMMANDS[model], "--csv", str(args.csv), "--split", "hash",
                       "--split-file", str(folder / "split.csv"), "--seed", str(info["seed"]),
                       "--output", str(output)]
            if args.drop_features:
                command += ["--drop-features", *args.drop_features]
            print(f"{model} {folder.name}", flush=True)
            log = args.root / "logs" / f"{model}_{folder.name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def program_table(predictions):
    """One row per program: label, share of its rows classified correctly, majority-vote correctness."""
    correct = predictions.label == predictions.prediction
    table = predictions.assign(correct=correct).groupby("hash").agg(
        label=("label", "first"), rows=("label", "size"), row_accuracy=("correct", "mean"))
    table["majority_correct"] = table.row_accuracy > 0.5
    return table


def cluster_bootstrap(predictions, draws=2000, seed=0):
    """95% intervals for pooled row F1 and program majority accuracy, resampling whole programs.

    Works on per-program confusion counts, so each draw is a weighted sum rather than a re-concatenation.
    """
    counts = predictions.assign(
        tp=(predictions.label == 1) & (predictions.prediction == 1),
        fp=(predictions.label == 0) & (predictions.prediction == 1),
        fn=(predictions.label == 1) & (predictions.prediction == 0),
        correct=predictions.label == predictions.prediction,
    ).groupby("hash")[["tp", "fp", "fn", "correct"]].agg(["sum", "mean"])
    tp, fp, fn = (counts[(c, "sum")].to_numpy() for c in ("tp", "fp", "fn"))
    majority = (counts[("correct", "mean")] > 0.5).to_numpy()
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(tp), np.full(len(tp), 1 / len(tp)), size=draws)
    stp, sfp, sfn = weights @ tp, weights @ fp, weights @ fn
    f1 = 2 * stp / np.maximum(2 * stp + sfp + sfn, 1)
    accuracy = weights @ majority / len(tp)
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return interval(f1), interval(accuracy)


def load_predictions(root, model):
    frames = []
    for folder in sorted((root / "models" / model).glob("rep*_fold*")):
        p = pd.read_csv(folder / "predictions.csv")
        frames.append(p.assign(repeat=int(folder.name.split("_")[0][3:]), fold=int(folder.name.split("fold")[1])))
    return pd.concat(frames, ignore_index=True) if frames else None


def summarize_model(predictions, draws):
    repeats = sorted(predictions.repeat.unique())
    row_f1 = [f1_score(g.label, g.prediction) for _, g in predictions.groupby("repeat")]
    # Pooled over all test rows of a repeat (malware = positive), then averaged over repeats.
    pooled = {name: float(np.mean([metric(g.label, g.prediction) for _, g in predictions.groupby("repeat")]))
              for name, metric in (("accuracy", accuracy_score), ("precision", precision_score),
                                   ("recall", recall_score))}
    fold_f1 = [f1_score(g.label, g.prediction) for _, g in predictions.groupby(["repeat", "fold"])]
    per_repeat = [program_table(g) for _, g in predictions.groupby("repeat")]
    majority = [t.majority_correct.mean() for t in per_repeat]
    # Intervals use repeat 0, a single complete pass in which every program is tested once.
    f1_interval, majority_interval = cluster_bootstrap(predictions[predictions.repeat == repeats[0]], draws)
    return {
        "repeats": len(repeats), "runs": int(predictions.groupby(["repeat", "fold"]).ngroups),
        "pooled_row_f1_mean_over_repeats": float(np.mean(row_f1)), "pooled_row_f1_per_repeat": row_f1,
        **{f"pooled_row_{name}_mean_over_repeats": value for name, value in pooled.items()},
        "fold_row_f1_mean": float(np.mean(fold_f1)), "fold_row_f1_sd": float(np.std(fold_f1, ddof=1)),
        "fold_row_f1_min": float(np.min(fold_f1)), "fold_row_f1_max": float(np.max(fold_f1)),
        "program_majority_accuracy_mean_over_repeats": float(np.mean(majority)),
        "program_majority_accuracy_per_repeat": [float(m) for m in majority],
        "repeat0_row_f1_ci95": f1_interval,
        "repeat0_program_majority_accuracy_ci95": majority_interval,
    }


def cmd_summarize(args):
    summary, per_program = {}, []
    for model in args.models:
        predictions = load_predictions(args.root, model)
        if predictions is None:
            continue
        summary[model] = summarize_model(predictions, args.draws)
        table = pd.concat([program_table(g).assign(repeat=r) for r, g in predictions.groupby("repeat")])
        per_program.append(table.groupby(["hash", "label"]).agg(
            row_accuracy=("row_accuracy", "mean"), majority_correct_share=("majority_correct", "mean")
        ).add_prefix(f"{model}_"))
        print(model, json.dumps(summary[model], indent=1), flush=True)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.concat(per_program, axis=1).reset_index().to_csv(args.root / "per_program.csv", index=False)
    print(f"Saved {args.root / 'summary.json'} and {args.root / 'per_program.csv'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=CSV)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("splits")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=list(COMMANDS), required=True)
    p.add_argument("--splits", type=Path, help="Folder of fold splits (default: ROOT/splits).")
    p.add_argument("--drop-features", nargs="+", default=[], metavar="NAME")
    p = sub.add_parser("summarize")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=list(COMMANDS))
    p.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    args.csv = args.csv.resolve()
    for name in ("root", "output", "splits"):
        if getattr(args, name, None) is not None:
            setattr(args, name, getattr(args, name).resolve())
    {"splits": cmd_splits, "run": cmd_run, "summarize": cmd_summarize}[args.command](args)


if __name__ == "__main__":
    main()
