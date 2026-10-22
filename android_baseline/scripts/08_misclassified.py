"""Apps whose majority vote is wrong in the variant-2 (no clock-like) grouped run, with a pattern summary."""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "out"
p = pd.read_parquet(OUT / "ablation" / "predictions_v2_no_clock.parquet")
p["correct"] = (p["pred"] == (p["label"] == "malware").astype(int)).astype(int)
a = p.groupby(["app_id", "label"]).agg(sampled_rows=("pred", "size"), correct_frac=("correct", "mean"),
                                        mean_proba=("proba", "mean"), fold=("fold", "first")).reset_index()
a["vote_correct"] = ((a["correct_frac"] > 0.5) | ((a["correct_frac"] == 0.5) & (a["label"] == "malware"))).astype(int)
apps = pd.read_csv(OUT / "apps.csv")[["app_id", "group_key", "n_rows", "n_threads", "n_procs", "sweeps"]]
a = a.merge(apps, on="app_id")
base = pd.read_csv(OUT / "app_level_group.csv")[["app_id", "vote_correct", "correct_frac"]].rename(
    columns={"vote_correct": "baseline_vote_correct", "correct_frac": "baseline_correct_frac"})
a = a.merge(base, on="app_id")
bad = a[a.vote_correct == 0].sort_values(["label", "correct_frac"])
bad[["app_id", "label", "n_rows", "n_threads", "n_procs", "sampled_rows", "correct_frac", "mean_proba", "baseline_correct_frac",
     "baseline_vote_correct", "fold"]].to_csv(OUT / "ablation" / "misclassified_v2.csv", index=False)
print("misclassified:", len(bad), bad.label.value_counts().to_dict(), "of", a.label.value_counts().to_dict())
print("also wrong in baseline:", int((bad.baseline_vote_correct == 0).sum()))
for lab, g in a.groupby("label"):
    print(f"\n{lab}: median n_rows / n_threads / n_procs  correct apps vs misclassified")
    print(g.groupby("vote_correct")[["n_rows", "n_threads", "n_procs"]].median().to_string())
    print(" misclassified share by thread-count quartile:")
    q = pd.qcut(g.n_threads, 4, duplicates="drop"); print(g.groupby(q, observed=True).vote_correct.apply(lambda x: round(1 - x.mean(), 3)).to_string())
print("\nmisclassified correct_frac distribution:\n", bad.correct_frac.describe().round(3).to_string())
print("\nbad apps by fold:", bad.fold.value_counts().sort_index().to_dict())
pd.set_option("display.width", 220, "display.max_rows", 100)
print(bad[["app_id", "label", "n_rows", "n_threads", "n_procs", "correct_frac", "baseline_correct_frac"]].round(3).to_string(index=False))
