"""Draw the leakage-analysis figures from saved run outputs (no training).

Inputs:
  runpod-results/runs/paper_{row,hash}_five/seed_N/metrics.json   Transformer, TensorFlow
  runs/temporal/transformer/seed_N/metrics.json                   Transformer, PyTorch, temporal split
  runs/baselines_{row,hash}_knn_rf/{knn,rf}/seed_N/metrics.json   1-NN and RF, saved Transformer splits
  runs/temporal/{knn,rf}/seed_N/metrics.json                      1-NN and RF, temporal split
  runs/nn_distance/per_row.csv.gz                                 scripts/nearest_neighbor_distance.py

    python scripts/plot_leakage_figures.py
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "leakage"
SPLITS = ("row", "temporal", "hash")
SPLIT_LABEL = {"row": "Row split", "temporal": "Within-ID temporal split", "hash": "Hash (ID-disjoint) split"}
# Categorical slots 1-3 of the validated default palette, fixed per split in every figure.
COLOR = {"row": "#2a78d6", "temporal": "#eb6834", "hash": "#1baf7a"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
MODELS = {"Transformer": {"row": "runpod-results/runs/paper_row_five/seed_*/metrics.json",
                          "temporal": "runs/temporal/transformer/seed_*/metrics.json",
                          "hash": "runpod-results/runs/paper_hash_five/seed_*/metrics.json"},
          "Random forest": {"row": "runs/baselines_row_knn_rf/rf/seed_*/metrics.json",
                            "temporal": "runs/temporal/rf/seed_*/metrics.json",
                            "hash": "runs/baselines_hash_knn_rf/rf/seed_*/metrics.json"},
          "1-NN (lookup)": {"row": "runs/baselines_row_knn_rf/knn/seed_*/metrics.json",
                            "temporal": "runs/temporal/knn/seed_*/metrics.json",
                            "hash": "runs/baselines_hash_knn_rf/knn/seed_*/metrics.json"}}


def f1_values(pattern):
    paths = sorted(ROOT.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return [json.loads(p.read_text())["classification_report"]["malware"]["f1-score"] for p in paths]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def f1_figure():
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    style(ax)
    offsets = {"row": -0.22, "temporal": 0.0, "hash": 0.22}
    rows = []
    for x, (model, patterns) in enumerate(MODELS.items()):
        for split in SPLITS:
            values = f1_values(patterns[split])
            mean = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            rows.append({"model": model, "split": split, "runs": len(values), "f1_mean": mean, "f1_sd": sd})
            px = x + offsets[split]
            ax.scatter(np.full(len(values), px), values, s=14, color=COLOR[split], alpha=0.35,
                       edgecolors="none", zorder=2)
            ax.errorbar(px, mean, yerr=sd, fmt="o", ms=8, color=COLOR[split], ecolor=COLOR[split],
                        elinewidth=2, capsize=0, mec="white", mew=2, zorder=3,
                        label=SPLIT_LABEL[split] if x == 0 else None)
            ax.annotate(f"{mean:.5f}" if mean > 0.999 else f"{mean:.3f}", (px, mean), xytext=(7, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(MODELS)), MODELS.keys())
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.set_ylim(0.6, 1.03)
    ax.set_ylabel("Malware F1 (row level)", color=INK)
    ax.set_title("F1 by evaluation split: mean ± SD over seeds, individual runs faint", loc="left",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figure_4_f1_by_split.png")
    plt.close(fig)
    return pd.DataFrame(rows)


def distance_figure():
    rows = pd.read_csv(ROOT / "runs" / "nn_distance" / "per_row.csv.gz")
    floor = 1e-4
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for split in SPLITS:
        d = np.sort(np.maximum(rows.loc[rows.split == split, "d_nn"].to_numpy(), floor))
        y = np.arange(1, len(d) + 1) / len(d)
        ax.step(d, y, where="post", color=COLOR[split], linewidth=2, label=SPLIT_LABEL[split])
        raw = rows.loc[rows.split == split, "d_nn"]
        near, exact = float((raw <= floor).mean()), float((raw == 0).mean())
        if near > 0:
            ax.annotate(f"{near:.0%} within 0.0001 ({exact:.0%} identical)", (floor, near), xytext=(8, -9),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(floor * 0.8, 10)
    ax.set_ylim(0, 1.01)
    ticks = [floor, 1e-3, 1e-2, 1e-1, 1, 10]
    ax.set_xticks(ticks, ["≤0.0001", "0.001", "0.01", "0.1", "1", "10"])
    ax.set_xlabel("Euclidean distance from test row to nearest training row (Min-Max features, no millisecond)",
                  color=INK)
    ax.set_ylabel("Share of test rows within distance", color=INK)
    ax.set_title("How close is each test row to the training set?", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figure_5_nearest_neighbor_distance.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = f1_figure()
    distance_figure()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"Saved figures to {OUT}")


if __name__ == "__main__":
    main()
