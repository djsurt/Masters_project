"""Random-column control for the counter-group ablation (Kaggle, grouped CV, random forest).

Question: does dropping the six counter-like columns hurt more than dropping six random informative
columns? Each draw removes 6 of the 19 informative feature *units* and retrains the random forest on the
same 15 program-disjoint folds as ``scripts/grouped_cv.py`` (``runs/grouped_cv/splits``).

- The 11 constant columns are dropped in every run (they carry nothing). ``millisecond`` is always kept.
- Byte-identical columns form one unit (``shared_vm`` = ``end_data`` = ``maj_flt``, the priority values;
  112 occurs only in malware). Dropping one copy would remove no information, so a unit is dropped whole.
- Fixed sets run on the same folds: ``none`` (constants only), ``counters`` (the six counter-like
  columns, as in ``runs/grouped_cv_no_counters``), ``priority`` and ``counters+priority``.
- Draws are distinct 6-unit sets from ``numpy.random.default_rng(seed)``.

Features are Min-Max scaled per column on the training partition, so dropping columns after scaling is the
same as dropping them before. The RF matches ``malware_detection.baselines`` (100 trees, seed from
``fold.json``) and fits on the training partition only. Metrics follow ``grouped_cv.py summarize``: row F1
pooled over all test rows of a repeat, and program majority-vote accuracy, each averaged over the 3 repeats.

The control shows whether the counter group carries unusually much of the program-disjoint signal. It does
not show why (recording order remains an inference).

    python scripts/random_column_control.py --draws 100 --output runs/random_column_control
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from malware_detection.baselines.models import build_classical_model  # noqa: E402
from malware_detection.pytorch.data import prepare_data  # noqa: E402

CSV = ROOT / "data" / "Malware dataset.csv"
COUNTERS = ("static_prio", "nvcsw", "utime", "vm_truncate_count", "map_count", "exec_vm")
PRIORITY = ("shared_vm", "end_data", "maj_flt")


def feature_units(df):
    """Constant columns, and informative columns grouped into byte-identical units."""
    features = [c for c in df.columns if c not in {"hash", "classification", "millisecond"}]
    constant = [c for c in features if df[c].nunique() == 1]
    units = {}
    for column in (c for c in features if c not in constant):
        key = df[column].to_numpy().tobytes()
        units.setdefault(key, []).append(column)
    return constant, [tuple(u) for u in units.values()]


def load_folds(splits, constant):
    folds = []
    for folder in sorted(p for p in splits.iterdir() if (p / "fold.json").is_file()):
        info = json.loads((folder / "fold.json").read_text())
        parts, _, features = prepare_data(CSV, "hash", info["seed"], folder / "split.csv", constant)
        folds.append(dict(info, features=features, train=parts["train"], test=parts["test"],
                          hash=parts["test"]["hashes"]))
    return folds


def evaluate(folds, drop, n_jobs):
    """Pooled row F1 and program vote accuracy (means over repeats) after dropping ``drop``."""
    rows = []
    for fold in folds:
        keep = [i for i, name in enumerate(fold["features"]) if name not in drop]
        model = build_classical_model("rf", seed=fold["seed"], n_jobs=n_jobs)
        model.fit(fold["train"]["x"][:, keep], fold["train"]["y"].astype(int))
        prediction = model.predict(fold["test"]["x"][:, keep]).astype(int)
        rows.append(pd.DataFrame(dict(repeat=fold["repeat"], fold=fold["fold"], hash=fold["hash"],
                                      label=fold["test"]["y"].astype(int), prediction=prediction)))
    p = pd.concat(rows)
    f1 = [f1_score(g.label, g.prediction) for _, g in p.groupby("repeat")]
    p["correct"] = p.label == p.prediction
    vote = p.groupby(["repeat", "hash"]).correct.mean().gt(0.5).groupby("repeat").mean()
    fold_f1 = [f1_score(g.label, g.prediction) for _, g in p.groupby(["repeat", "fold"])]
    return dict(row_f1=float(np.mean(f1)), program_accuracy=float(vote.mean()), fold_f1=fold_f1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=ROOT / "runs" / "grouped_cv" / "splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--size", type=int, default=6, help="Units dropped per random draw.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    if args.output.exists():
        sys.exit(f"Output exists; choose a new folder: {args.output}")

    df = pd.read_csv(CSV)
    constant, units = feature_units(df)
    by_column = {c: u for u in units for c in u}
    counter_units = sorted({by_column[c] for c in COUNTERS})
    priority_unit = by_column[PRIORITY[0]]
    if len(counter_units) != len(COUNTERS) or set(priority_unit) != set(PRIORITY):
        sys.exit("Counter or priority columns are not the expected feature units.")
    print(f"{len(constant)} constant columns, {len(units)} informative units", flush=True)
    folds = load_folds(args.splits, constant)
    print(f"{len(folds)} folds loaded", flush=True)

    rng = np.random.default_rng(args.seed)
    draws, seen = [], set()
    while len(draws) < args.draws:
        pick = tuple(sorted(rng.choice(len(units), size=args.size, replace=False)))
        if pick not in seen:
            seen.add(pick)
            draws.append([units[i] for i in pick])
    fixed = {"none": [], "counters": counter_units, "priority": [priority_unit],
             "counters+priority": counter_units + [priority_unit]}

    args.output.mkdir(parents=True)
    records = []
    jobs = [(name, "fixed", u) for name, u in fixed.items()] + [(f"draw{i:03d}", "random", u)
                                                               for i, u in enumerate(draws)]
    for name, kind, chosen in jobs:
        drop = {c for unit in chosen for c in unit}
        result = evaluate(folds, drop, args.n_jobs)
        records.append(dict(name=name, kind=kind, units=" | ".join("+".join(u) for u in chosen),
                            includes_counters=sum(u in counter_units for u in chosen),
                            includes_priority=priority_unit in chosen, **result))
        print(f"{name:18s} F1 {result['row_f1']:.4f}  programs {result['program_accuracy']:.3f}  "
              f"[{records[-1]['units']}]", flush=True)
        pd.DataFrame(records).drop(columns="fold_f1").to_csv(args.output / "draws.csv", index=False)

    table = pd.DataFrame(records)
    random = table[table.kind == "random"]
    summary = {"draws": len(random), "size": args.size, "seed": args.seed, "constant_columns": constant,
               "units": ["+".join(u) for u in units], "fixed": {}}
    for _, row in table[table.kind == "fixed"].iterrows():
        summary["fixed"][row["name"]] = {
            "row_f1": row.row_f1, "program_accuracy": row.program_accuracy,
            "random_draws_with_f1_at_or_below": int((random.row_f1 <= row.row_f1).sum()),
            "random_draws_with_programs_at_or_below": int((random.program_accuracy <= row.program_accuracy).sum()),
        }
    summary["random_row_f1"] = {q: float(random.row_f1.quantile(v)) for q, v in
                                (("min", 0), ("p05", .05), ("median", .5), ("p95", .95), ("max", 1))}
    summary["random_program_accuracy"] = {q: float(random.program_accuracy.quantile(v)) for q, v in
                                          (("min", 0), ("p05", .05), ("median", .5), ("p95", .95), ("max", 1))}
    no_counter = random[random.includes_counters == 0]
    summary["random_without_any_counter"] = {"draws": len(no_counter),
                                             "row_f1_min": float(no_counter.row_f1.min()) if len(no_counter) else None}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame([dict(name=r["name"], repeat_fold=i, f1=f) for r in records for i, f in enumerate(r["fold_f1"])]
                 ).to_csv(args.output / "fold_f1.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("fixed", "random_row_f1", "random_program_accuracy",
                                              "random_without_any_counter")}, indent=2))


if __name__ == "__main__":
    main()
