"""Baseline sample: up to 2,000 rows per app, stratified by thread (pid), seed 0.

Per app with more than 2,000 rows: every thread gets a share proportional to its row count
(at least 1 row, at most all its rows). If an app has more than 2,000 threads, 2,000 threads
are drawn at random and contribute one row each. Apps with <= 2,000 rows are taken whole.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CAP, SEED = 2000, 0


def allocate(sizes, cap):
    t = len(sizes)
    alloc = np.minimum(sizes, np.maximum(1, np.floor(cap * sizes / sizes.sum()).astype(int)))
    frac = cap * sizes / sizes.sum() - np.floor(cap * sizes / sizes.sum())
    while alloc.sum() < cap:  # hand out the remainder by largest fractional part, within capacity
        room = alloc < sizes
        if not room.any():
            break
        i = np.argmax(np.where(room, frac, -1))
        alloc[i] += 1
        frac[i] = -1
    while alloc.sum() > cap:  # min-1 rule can overshoot: trim the largest allocations
        i = np.argmax(alloc)
        alloc[i] -= 1
    return alloc


def sample_app(app_id, pid, row_idx):
    rng = np.random.default_rng([SEED, int(hashlib.sha256(app_id.encode()).hexdigest()[:8], 16)])
    if len(row_idx) <= CAP:
        return np.arange(len(row_idx))
    threads, inv, sizes = np.unique(pid, return_inverse=True, return_counts=True)
    if len(threads) > CAP:
        keep_t = rng.choice(len(threads), CAP, replace=False)
        alloc = np.zeros(len(threads), dtype=int)
        alloc[keep_t] = 1
    else:
        alloc = allocate(sizes, CAP)
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    picks = [order[bounds[t]:bounds[t + 1]][rng.choice(sizes[t], alloc[t], replace=False)]
             for t in range(len(threads)) if alloc[t]]
    return np.sort(np.concatenate(picks))


if __name__ == "__main__":
    apps = pd.read_csv(OUT / "apps.csv")
    parts = []
    for r in apps.itertuples():
        t = pq.read_table(OUT / "parquet" / r.label / f"{r.app_id}.parquet", columns=["pid", "row_idx"]).to_pandas()
        sel = sample_app(r.app_id, t["pid"].to_numpy(), t["row_idx"].to_numpy())
        s = t.iloc[sel].copy()
        s.insert(0, "app_id", r.app_id); s.insert(1, "label", r.label); s.insert(2, "group_key", r.group_key)
        parts.append(s)
    s = pd.concat(parts, ignore_index=True)
    s["row_id"] = s["app_id"] + ":" + s["row_idx"].astype(str)
    assert s["row_id"].is_unique
    s.to_parquet(OUT / "sample_row_ids.parquet", compression="zstd", index=False)
    print("sample rows:", len(s), "apps:", s["app_id"].nunique())
    print(s.groupby("label").agg(rows=("row_id", "size"), apps=("app_id", "nunique")))
    pa_ = s.groupby("app_id").size()
    print("rows/app min/median/max:", pa_.min(), pa_.median(), pa_.max(), "| apps at cap:", int((pa_ == CAP).sum()))
    full = apps.set_index("app_id")["n_threads"]
    kept_t = s.groupby("app_id")["pid"].nunique()
    print("thread coverage (sampled/all threads) mean:", round((kept_t / full.loc[kept_t.index]).mean(), 3))
