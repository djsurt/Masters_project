"""What does program-disjoint performance rely on? Single-feature checks, importance, and ablation.

Uses the grouped cross-validation folds written by ``scripts/grouped_cv.py splits`` (repeat 0 by
default, in which every program is tested once). ``millisecond`` is excluded from every analysis
here; it is a time counter shared by all programs.

1. separability: for each feature, the AUC of the per-program median against the label over the
   100 programs (no training). 0.5 = no information; 0 or 1 = the feature alone ranks every
   malware program above or below every benign one. ``auc_strength`` = max(AUC, 1 - AUC).
2. single_feature: a depth-3 decision tree trained on one feature at a time under grouped CV,
   scored on held-out programs (pooled row F1 and program majority-vote accuracy).
3. importance: permutation importance (drop in held-out row F1) of the saved grouped-CV random
   forests, averaged over folds.
4. ablation: random forest under grouped CV after removing the top-k features ranked by
   ``importance``.

    python scripts/shortcut_analysis.py --root runs/grouped_cv --output runs/shortcut
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from malware_detection.baselines.models import build_classical_model  # noqa: E402
from malware_detection.pytorch.data import TIME_COLUMN, prepare_data  # noqa: E402


def program_scores(hashes, y, prediction):
    frame = pd.DataFrame({"hash": hashes, "correct": y == prediction})
    return float((frame.groupby("hash").correct.mean() > 0.5).mean())


def load_folds(root, csv, repeat):
    folds = []
    for folder in sorted((root / "splits").glob(f"rep{repeat}_fold*")):
        info = json.loads((folder / "fold.json").read_text())
        parts, _, features = prepare_data(csv, "hash", info["seed"], folder / "split.csv")
        folds.append({"name": folder.name, "seed": info["seed"], "parts": parts})
    return folds, features


def separability(csv, features):
    df = pd.read_csv(csv)
    medians = df.groupby("hash")[features].median()
    labels = df.groupby("hash").classification.first().eq("malware").astype(int)
    rows = []
    for name in features:
        auc = roc_auc_score(labels, medians[name]) if medians[name].nunique() > 1 else 0.5
        rows.append({"feature": name, "program_median_auc": auc, "auc_strength": max(auc, 1 - auc),
                     "programs_constant": int(df.groupby("hash")[name].nunique().eq(1).sum()),
                     "distinct_program_medians": int(medians[name].nunique())})
    return pd.DataFrame(rows)


def evaluate(folds, columns, build):
    """Pooled held-out row F1 and program majority accuracy over the given folds."""
    y, prediction, hashes = [], [], []
    for fold in folds:
        train, test = fold["parts"]["train"], fold["parts"]["test"]
        model = build(fold["seed"]).fit(train["x"][:, columns], train["y"].astype(int))
        y.append(test["y"].astype(int))
        prediction.append(model.predict(test["x"][:, columns]))
        hashes.append(test["hashes"])
    y, prediction, hashes = map(np.concatenate, (y, prediction, hashes))
    return {"row_f1": float(f1_score(y, prediction)), "program_accuracy": program_scores(hashes, y, prediction)}


def importance(root, folds, features, keep):
    rows = []
    for fold in folds:
        with (root / "models" / "rf" / fold["name"] / "best.pkl").open("rb") as stream:
            model = pickle.load(stream)
        test = fold["parts"]["test"]
        result = permutation_importance(model, test["x"], test["y"].astype(int), scoring="f1",
                                        n_repeats=3, random_state=fold["seed"], n_jobs=-1)
        rows.append(result.importances_mean)
    mean = np.mean(rows, axis=0)
    return pd.DataFrame({"feature": features, "permutation_f1_drop": mean}).iloc[keep]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "Malware dataset.csv")
    parser.add_argument("--root", type=Path, required=True, help="grouped_cv.py output folder")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--ablation-k", type=int, nargs="+", default=[1, 2, 3, 5, 8, 12])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists; refusing to overwrite: {args.output}")

    folds, features = load_folds(args.root, args.csv, args.repeat)
    keep = [i for i, name in enumerate(features) if name != TIME_COLUMN]
    names = [features[i] for i in keep]

    table = separability(args.csv, names)
    tree = lambda seed: DecisionTreeClassifier(max_depth=3, random_state=seed)
    single = [evaluate(folds, [i], tree) for i in keep]
    table["single_tree_row_f1"] = [s["row_f1"] for s in single]
    table["single_tree_program_accuracy"] = [s["program_accuracy"] for s in single]
    table = table.merge(importance(args.root, folds, features, keep), on="feature")
    table = table.sort_values("permutation_f1_drop", ascending=False).reset_index(drop=True)
    print(table.round(4).to_string(), flush=True)

    rf = lambda seed: build_classical_model("rf", seed=seed, n_jobs=-1)
    ranked = list(table.feature)
    ablation = [{"removed": 0, "removed_features": [], **evaluate(folds, keep, rf)}]
    for k in args.ablation_k:
        removed = ranked[:k]
        columns = [features.index(n) for n in names if n not in removed]
        ablation.append({"removed": k, "removed_features": removed, **evaluate(folds, columns, rf)})
        print(json.dumps(ablation[-1]), flush=True)

    args.output.mkdir(parents=True)
    table.to_csv(args.output / "features.csv", index=False)
    (args.output / "ablation.json").write_text(json.dumps(ablation, indent=2) + "\n")
    print(f"Saved {args.output / 'features.csv'} and {args.output / 'ablation.json'}")


if __name__ == "__main__":
    main()
