"""Audit what the Kaggle columns really contain, starting with ``static_prio`` (no training).

Linux keeps prio/static_prio/normal_prio in 100-139 (120 by default) and they do not drift on their
own. This script checks how each column actually behaves, to judge whether the header matches the
values and whether the strongest columns record program behaviour or collection conditions.

Outputs (in --output):
  columns.csv          per column: range, distinct values, share of programs where it is constant or
                       never decreases over time, label AUC of the program median, rank correlation
                       of the program's first value with static_prio's first value, identical columns
  recording_order.json label-run test on programs sorted by first static_prio value
  figure_6_static_prio_over_time.png, figure_7_counter_columns.png  (also copied to --figures)

    python scripts/column_audit.py --output runs/column_audit --figures docs/figures/leakage
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASS_COLOR = {"benign": "#2a78d6", "malware": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def load(csv):
    df = pd.read_csv(csv).sort_values(["hash", "millisecond"]).reset_index(drop=True)
    features = [c for c in df.columns if c not in ("hash", "classification", "millisecond")]
    return df, features


def identical_groups(df, features):
    """Groups of columns whose values are identical on every row."""
    groups, seen = [], set()
    for i, a in enumerate(features):
        if a in seen:
            continue
        group = [a] + [b for b in features[i + 1:] if b not in seen and df[a].equals(df[b])]
        seen.update(group)
        if len(group) > 1:
            groups.append(group)
    return groups


def column_profile(df, features):
    grouped = df.groupby("hash")
    first = grouped[features].first()
    medians = grouped[features].median()
    malware = grouped.classification.first().eq("malware").astype(int)
    order = first.static_prio.rank()
    groups = {name: group for group in identical_groups(df, features) for name in group}
    rows = []
    for name in features:
        constant_everywhere = df[name].nunique() == 1
        auc = 0.5 if medians[name].nunique() == 1 else roc_auc_score(malware, medians[name])
        rows.append({
            "column": name, "min": df[name].min(), "max": df[name].max(), "distinct": df[name].nunique(),
            "constant_in_all_rows": constant_everywhere,
            "programs_constant_over_time": float(grouped[name].nunique().eq(1).mean()),
            "programs_never_decreasing": float(grouped[name].apply(
                lambda s: bool((np.diff(s.to_numpy()) >= 0).all())).mean()),
            "label_auc_strength": max(auc, 1 - auc),
            "spearman_first_value_vs_static_prio": (np.nan if constant_everywhere else
                                                    float(first[name].rank().corr(order))),
            "identical_to": ";".join(c for c in groups.get(name, []) if c != name),
        })
    return pd.DataFrame(rows)


def label_runs(labels):
    return int(1 + np.count_nonzero(labels[1:] != labels[:-1]))


def recording_order(df, permutations=20000, seed=0):
    """Do labels form long runs when programs are ordered by first static_prio value?

    Under no relation between order and label, the number of label runs among 50 + 50 programs is
    about 51. Far fewer runs means the classes occupy separate stretches of the ordering.
    """
    first = df.groupby("hash").agg(static_prio=("static_prio", "first"), label=("classification", "first"))
    labels = first.sort_values(["static_prio"], kind="mergesort").label.eq("malware").to_numpy()
    observed = label_runs(labels)
    rng = np.random.default_rng(seed)
    null = np.array([label_runs(rng.permutation(labels)) for _ in range(permutations)])
    return {"programs": int(len(labels)), "malware": int(labels.sum()), "observed_runs": observed,
            "null_mean_runs": float(null.mean()), "null_min_runs": int(null.min()),
            "p_value_at_most_observed": float((np.sum(null <= observed) + 1) / (permutations + 1))}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_over_time(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=200, sharey=True)
    for ax, label in zip(axes, ("benign", "malware")):
        part = df[df.classification == label]
        for _, program in part.groupby("hash"):
            ax.plot(program.millisecond, program.static_prio, color=CLASS_COLOR[label], linewidth=1, alpha=0.7)
        ax.set_title(f"{label.capitalize()} programs (n={part.hash.nunique()})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Time step (millisecond column)", color=INK)
        style(ax)
    axes[0].set_ylabel("static_prio column value", color=INK)
    fig.suptitle("static_prio only steps up within a program (98 of 100) and is far above the kernel range 100–139",
                 color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_counters(df, path):
    first = df.groupby("hash").agg(static_prio=("static_prio", "first"), nvcsw=("nvcsw", "first"),
                                   label=("classification", "first"))
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=200)
    for label in ("benign", "malware"):
        part = first[first.label == label]
        ax.scatter(part.static_prio, part.nvcsw, s=36, color=CLASS_COLOR[label], edgecolor="white",
                   linewidth=1, label=f"{label} (n={len(part)})", zorder=3)
    ax.set_xlabel("static_prio at first time step", color=INK)
    ax.set_ylabel("nvcsw at first time step", color=INK)
    ax.set_title("First values of static_prio and nvcsw rise together;\nmalware programs sit in tight groups",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "Malware dataset.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path, help="Also copy the figures here.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists; refusing to overwrite: {args.output}")

    df, features = load(args.csv)
    profile = column_profile(df, features)
    order = recording_order(df)
    pd.set_option("display.width", 220)
    print(profile.round(3).to_string(index=False))
    print(json.dumps(order, indent=2))

    args.output.mkdir(parents=True)
    profile.to_csv(args.output / "columns.csv", index=False)
    (args.output / "recording_order.json").write_text(json.dumps(order, indent=2) + "\n")
    figures = [args.output / "figure_6_static_prio_over_time.png", args.output / "figure_7_counter_columns.png"]
    figure_over_time(df, figures[0])
    figure_counters(df, figures[1])
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        for figure in figures:
            shutil.copy(figure, args.figures / figure.name)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
