"""Profile every feature for clock-like behaviour (large absolute values / steady increase within a thread)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "out"
s = pd.read_parquet(OUT / "sample_row_ids.parquet", columns=["app_id", "pid", "row_idx", "label"])
feats = json.loads((OUT / "features.json").read_text())["features"]
X = np.load(OUT / "cache" / "X.npy", mmap_mode="r")
app = s["app_id"].astype("category").cat.codes.to_numpy()
order = np.lexsort((s["row_idx"].to_numpy(), s["pid"].to_numpy(), app))
same = (app[order][1:] == app[order][:-1]) & (s["pid"].to_numpy()[order][1:] == s["pid"].to_numpy()[order][:-1])
sid = np.concatenate([[0], np.cumsum(~same)])  # series id per sorted row
y = (s["label"] == "malware").to_numpy()
first = np.r_[True, sid[1:] != sid[:-1]]
app_first = app[order][first]; y_series = y[order][first]
n_per = np.bincount(sid)
rows = []
sub = np.random.default_rng(0).choice(len(s), 400_000, replace=False)
for j, f in enumerate(feats):
    v = np.asarray(X[:, j])[order].astype(np.float64)
    d = np.diff(v); d[~same] = 0
    dec = np.bincount(sid[1:], weights=(d < 0).astype(float), minlength=len(n_per))
    inc = np.bincount(sid[1:], weights=(d > 0).astype(float), minlength=len(n_per))
    ok = n_per >= 5
    mono = ((dec == 0) & (inc > 0))[ok].mean()
    strict = (inc[ok] / (n_per[ok] - 1) > 0.9).mean()
    am = pd.Series(v).groupby(app[order]).median()
    ya = pd.Series(y[order]).groupby(app[order]).first()
    rows.append(dict(feature=f, median=np.median(v), p99=np.percentile(v, 99), max=v.max(),
                     series_monotone_frac=round(mono, 3), series_rising_gt90pct=round(strict, 3),
                     app_median_auc=round(roc_auc_score(ya, am), 3)))
r = pd.DataFrame(rows)
# near-duplicate columns on a row subsample
M = np.asarray(X[np.sort(sub)]).astype(np.float64)
c = np.corrcoef(M.T); np.fill_diagonal(c, 0)
r["near_copy_of"] = [", ".join(feats[k] for k in np.where(np.abs(c[i]) > 0.9999)[0]) for i in range(len(feats))]
r.to_csv(OUT / "clock_profile.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)
print(r.sort_values("p99", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
