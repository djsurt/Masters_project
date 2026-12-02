"""Do recording batches contain both classes? (Kaggle; no training.)

The CSV has no session, date or device column, so batches are reconstructed from the counter-like columns,
whose first values rise together across programs (``column_audit.py``). Programs are ordered by the first
``static_prio`` value (the value at the lowest ``millisecond``), and the order is checked against the
other counters.

1. Order agreement: Spearman correlation between programs' first values of the counter columns.
2. Gap batches: split the order wherever consecutive first ``static_prio`` values differ by more than a
   threshold, for a range of thresholds; count batches that contain both classes.
3. Neighbourhood purity, without a threshold: for each program, the share of its ``k`` nearest programs in
   the order (``k/2`` on each side, fewer at the ends) with the same label. Also label runs along the order.
4. Model accuracy by neighbourhood: grouped-CV program accuracy (share of the 3 repeats in which a program's
   majority vote was correct, from ``per_program.csv``) for programs in mixed vs single-class neighbourhoods,
   for the full features and the run without the counter group.

The order is inferred, not logged. A mixed stretch rules out "the label is fully confounded with the batch",
but does not show that the rest of the data is free of batch effects.

    python scripts/session_check.py --output runs/session_check
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "Malware dataset.csv"
COUNTERS = ("static_prio", "nvcsw", "utime", "vm_truncate_count", "map_count", "exec_vm")
RESULTS = {"all_features": ROOT / "runs" / "grouped_cv" / "per_program.csv",
           "no_counters": ROOT / "runs" / "grouped_cv_no_counters" / "per_program.csv"}


def first_values(df):
    """One row per program, ordered by its first static_prio value (ties by hash)."""
    first = df.sort_values(["hash", "millisecond"]).groupby("hash").first()
    table = first[list(COUNTERS)].assign(malware=(first.classification == "malware").astype(int))
    return table.reset_index().sort_values(["static_prio", "hash"]).reset_index(drop=True)


def gap_batches(order, threshold):
    """Batch id per program: a new batch starts where the first static_prio jumps by more than threshold."""
    return (order.static_prio.diff().fillna(0) > threshold).cumsum()


def neighbourhood_agreement(labels, k):
    """Share of each program's k nearest programs in the order (excluding itself) with the same label."""
    labels = np.asarray(labels)
    n, half, out = len(labels), k // 2, []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if hi - lo - 1 < k:  # at the ends, take the k nearest available positions
            lo, hi = (0, k + 1) if lo == 0 else (n - k - 1, n)
        neighbours = np.r_[labels[lo:i], labels[i + 1:hi]]
        out.append(float(np.mean(neighbours == labels[i])))
    return np.array(out)


def runs(labels):
    labels = np.asarray(labels)
    return 1 + int(np.sum(labels[1:] != labels[:-1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", type=int, nargs="+", default=[25, 50, 100, 200, 300, 500, 1000])
    parser.add_argument("--k", type=int, nargs="+", default=[6, 10, 20])
    parser.add_argument("--mixed-below", type=float, default=0.8,
                        help="A neighbourhood is 'mixed' when same-label agreement is below this.")
    args = parser.parse_args(argv)
    if args.output.exists():
        sys.exit(f"Output exists; choose a new folder: {args.output}")

    order = first_values(pd.read_csv(CSV))
    summary = {"programs": len(order), "order_by": "first static_prio",
               "static_prio_first_range": [int(order.static_prio.min()), int(order.static_prio.max())]}

    rho = {c: float(spearmanr(order.static_prio, order[c]).statistic) for c in COUNTERS[1:]}
    consensus = order[list(COUNTERS)].rank().mean(axis=1)
    summary["order_agreement_spearman_vs_static_prio"] = rho
    summary["consensus_rank_spearman_vs_static_prio"] = float(spearmanr(order.static_prio, consensus).statistic)
    summary["label_runs"] = {"static_prio_order": runs(order.malware),
                             "consensus_order": runs(order.malware.to_numpy()[np.argsort(consensus.to_numpy(),
                                                                                          kind="stable")])}
    rng = np.random.default_rng(0)
    null = np.array([runs(rng.permutation(order.malware)) for _ in range(20000)])
    summary["label_runs"]["random_order_mean"] = float(null.mean())
    summary["label_runs"]["random_order_min"] = int(null.min())

    batches = []
    for threshold in args.thresholds:
        batch = gap_batches(order, threshold)
        stats = order.groupby(batch).malware.agg(["size", "mean"])
        mixed = stats[(stats["mean"] > 0) & (stats["mean"] < 1)]
        batches.append(dict(threshold=threshold, batches=len(stats), mixed_batches=len(mixed),
                            programs_in_mixed_batches=int(mixed["size"].sum()),
                            largest_batch=int(stats["size"].max()),
                            largest_mixed_batch_malware_benign=(
                                f"{int(round(mixed.loc[mixed['size'].idxmax(), 'mean'] * mixed['size'].max()))}/"
                                f"{int(mixed['size'].max() - round(mixed.loc[mixed['size'].idxmax(), 'mean'] * mixed['size'].max()))}"
                                if len(mixed) else "")))
    summary["gap_batches"] = batches

    results = {name: pd.read_csv(path).set_index("hash") for name, path in RESULTS.items() if path.is_file()}
    by_k = []
    for k in args.k:
        agreement = neighbourhood_agreement(order.malware, k)
        order[f"agreement_k{k}"] = agreement
        mixed = agreement < args.mixed_below
        row = dict(k=k, mixed_programs=int(mixed.sum()), single_class_programs=int((~mixed).sum()),
                   mixed_malware=int(order.malware[mixed].sum()), mixed_benign=int((1 - order.malware[mixed]).sum()))
        for name, table in results.items():
            for model in ("rf", "transformer"):
                column = f"{model}_majority_correct_share"
                if column not in table:
                    continue
                share = table.loc[order.hash, column].to_numpy()
                row[f"{name}_{model}_mixed"] = float(share[mixed].mean())
                row[f"{name}_{model}_single_class"] = float(share[~mixed].mean())
        by_k.append(row)
    summary["neighbourhoods"] = by_k
    summary["mixed_below"] = args.mixed_below

    args.output.mkdir(parents=True)
    order.to_csv(args.output / "program_order.csv", index=False)
    pd.DataFrame(batches).to_csv(args.output / "gap_batches.csv", index=False)
    pd.DataFrame(by_k).to_csv(args.output / "neighbourhoods.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
