"""Early detection: how much of an app's recording does each model need? (advisor item 6; no training)

Re-scores the saved app-disjoint test predictions of 12_transformer.py (K200 runs) using only part of each app:

- sweeps:   rows from the first s snapshot sweeps of the recording (about one sweep per second)
- first_k:  the first k sampled rows in recording order
- random_k: k sampled rows drawn at random from the whole recording (mean of --draws draws)

Decision rule: majority vote, ties count as malware (as in 13_compare.py). Apps with fewer rows or sweeps than
asked for use everything they have. "Rows" are the 03_sample.py sample (up to 2,000 per app), not all raw rows.
The models were trained on rows from whole recordings, so this measures early decisions, not models trained for
early detection. Intervals are a bootstrap over apps: they cover app sampling, not training randomness.

    .venv/bin/python -I android_baseline/scripts/15_early_detection.py [--draws 20] [--out DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "out" / "transformer" / "K200"
MODELS = {"lightgbm": "lightgbm_group_raw", "rf": "rf_group_raw",
          "transformer_log": "transformer_group_log", "transformer_minmax": "transformer_group_minmax"}
PAIRS = [("lightgbm", "transformer_log"), ("lightgbm", "transformer_minmax"),
         ("rf", "transformer_log"), ("lightgbm", "rf")]
SWEEPS = list(range(1, 31))
ROWS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
LONG = 20                       # sensitivity check: only apps with at least this many sweeps
ALL = "all"


def prefix_votes(pred, starts, take):
    """Malware votes among the first `take[i]` rows of each app; rows are grouped by app, apps begin at `starts`."""
    c = np.concatenate([[0], np.cumsum(pred, dtype=np.int64)])
    return c[starts + take] - c[starts]


def is_correct(votes, take, y):
    """Majority vote with ties counted as malware."""
    return ((2 * votes >= take).astype(int) == y).astype(float)


def reach(acc, tol):
    """Index of the first point from which accuracy stays within `tol` of the last point (rows of `acc` = curves)."""
    acc = np.atleast_2d(acc)
    bad = acc < acc[:, -1:] - tol - 1e-12
    return np.where(bad.any(1), acc.shape[1] - np.argmax(bad[:, ::-1], axis=1), 0)


def load():
    base = None
    for name, run in MODELS.items():
        d = pd.concat([pd.read_parquet(RUNS / run / f"fold{f}" / "predictions.parquet",
                                       columns=["row_id", "app_id", "label", "pred"]) for f in range(5)])
        d = d.rename(columns={"pred": name})
        if base is None:
            base = d
        else:
            base = base.merge(d[["row_id", name]], on="row_id", how="outer", validate="1:1", indicator=True)
            assert (base.pop("_merge") == "both").all(), f"{run} has different test rows"
    base["row_idx"] = base.row_id.str.rsplit(":", n=1).str[1].astype(int)
    base = base.drop(columns="row_id").sort_values(["app_id", "row_idx"], kind="stable").reset_index(drop=True)

    rank, n_sweeps = np.zeros(len(base), dtype=np.int32), {}
    for (app, label), g in base.groupby(["app_id", "label"], sort=False):
        s = pd.read_parquet(ROOT / "out" / "parquet" / label / f"{app}.parquet", columns=["row_idx", "sweep"])
        s = s.sort_values("row_idx")
        assert (np.diff(s.sweep) >= 0).all(), app
        uniq = np.unique(s.sweep)
        n_sweeps[app] = len(uniq)
        own = s.set_index("row_idx").sweep.loc[g.row_idx.values].values
        rank[g.index] = np.searchsorted(uniq, own) + 1       # 1 = first sweep of the recording
    base["sweep_rank"] = rank
    return base, n_sweeps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "early_detection")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    d, n_sweeps = load()
    apps = d.groupby("app_id", sort=False).agg(label=("label", "first"), n=("label", "size"))
    n, starts = apps.n.values, np.concatenate([[0], np.cumsum(apps.n.values)[:-1]])
    y = (apps.label == "malware").astype(int).values
    sweeps = np.array([n_sweeps[a] for a in apps.index])
    preds = {m: d[m].values for m in MODELS}
    app_no = np.repeat(np.arange(len(apps)), n)

    takes = {"sweeps": [], "first_k": []}
    no_early = {}
    for s in SWEEPS:
        t = np.bincount(app_no, weights=d.sweep_rank.values <= s, minlength=len(apps)).astype(int)
        no_early[s] = int((t == 0).sum())
        takes["sweeps"].append(np.maximum(t, 1))             # no sampled row yet: use its earliest one
    takes["sweeps"].append(n)
    takes["first_k"] = [np.minimum(k, n) for k in ROWS] + [n]
    points = {"sweeps": SWEEPS + [ALL], "first_k": ROWS + [ALL], "random_k": ROWS + [ALL]}

    ok, ties = {}, {}                                        # (mode, model) -> points x apps
    for mode, ts in takes.items():
        for m, p in preds.items():
            v = [prefix_votes(p, starts, t) for t in ts]
            ok[mode, m] = np.stack([is_correct(a, t, y) for a, t in zip(v, ts)])
            ties[mode, m] = [int((2 * a == t).sum()) for a, t in zip(v, ts)]
    rng = np.random.default_rng(0)
    for m in MODELS:
        ok["random_k", m], ties["random_k", m] = np.zeros_like(ok["first_k", m]), np.zeros(len(ROWS) + 1)
    for _ in range(args.draws):
        order = np.lexsort((rng.random(len(d)), app_no))     # shuffle rows inside each app
        for m, p in preds.items():
            q = p[order]
            for i, t in enumerate(takes["first_k"]):
                v = prefix_votes(q, starts, t)
                ok["random_k", m][i] += is_correct(v, t, y) / args.draws
                ties["random_k", m][i] += (2 * v == t).sum() / args.draws

    published = json.loads((RUNS / "summary.json").read_text())
    for (mode, m), o in ok.items():
        want = published[MODELS[m]]["app_vote_accuracy"]
        assert abs(o[-1].mean() - want) < 1e-9, (mode, m, o[-1].mean(), want)

    W = np.random.default_rng(0).multinomial(len(apps), np.full(len(apps), 1 / len(apps)), size=args.boot).astype(float)

    def ci(x, mask=None):
        w = W if mask is None else W * mask
        return np.percentile(w @ x / w.sum(1), [2.5, 97.5])

    curve, diffs, need = [], [], []
    long = sweeps >= LONG
    for (mode, m), o in ok.items():
        for i, pt in enumerate(points[mode]):
            row = dict(mode=mode, model=m, point=pt, accuracy=o[i].mean())
            row["ci_low"], row["ci_high"] = ci(o[i])
            for c, name in ((0, "benign"), (1, "malware")):
                row[f"{name}_accuracy"] = o[i][y == c].mean()
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = ci(o[i], y == c)
            row["balanced_accuracy"] = (row["benign_accuracy"] + row["malware_accuracy"]) / 2
            row["accuracy_long_apps"] = o[i][long].mean()
            row["ties"] = ties[mode, m][i]
            t = n if pt == ALL else (takes["sweeps"][i] if mode == "sweeps" else takes["first_k"][i])
            row["median_rows_used"] = float(np.median(t))
            have = sweeps if mode == "sweeps" else n
            row["apps_with_less"] = 0 if pt == ALL else int((have < pt).sum())
            curve.append(row)
        boot = W @ o.T / len(apps)
        for tol in (0.005, 0.01):
            pts = points[mode]
            r = np.sort(reach(boot, tol))
            lo, hi = r[int(.025 * len(r))], r[int(.975 * len(r)) - 1]
            need.append(dict(mode=mode, model=m, within_points=tol * 100, final_accuracy=o[-1].mean(),
                             needed=pts[reach(o.mean(1), tol)[0]], ci_low=pts[lo], ci_high=pts[hi]))
    for mode in points:
        for a, b in PAIRS:
            for i, pt in enumerate(points[mode]):
                x = ok[mode, a][i] - ok[mode, b][i]
                lo, hi = ci(x)
                diffs.append(dict(mode=mode, a=a, b=b, point=pt, diff_points=x.mean() * 100,
                                  ci_low=lo * 100, ci_high=hi * 100))
    for m in MODELS:
        for i, pt in enumerate(ROWS):
            x = ok["random_k", m][i] - ok["first_k", m][i]
            lo, hi = ci(x)
            diffs.append(dict(mode="random_minus_first", a=m, b=m, point=pt, diff_points=x.mean() * 100,
                              ci_low=lo * 100, ci_high=hi * 100))

    args.out.mkdir(parents=True)
    pd.DataFrame(curve).round(5).to_csv(args.out / "curve.csv", index=False)
    pd.DataFrame(diffs).round(4).to_csv(args.out / "paired_differences.csv", index=False)
    pd.DataFrame(need).round(5).to_csv(args.out / "needed.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(dict(
        n_apps=len(apps), n_malware=int(y.sum()), n_rows=len(d), draws=args.draws, bootstrap=args.boot,
        runs=MODELS, tie_rule="malware", n_long_apps=int(long.sum()), long_apps_min_sweeps=LONG,
        median_sweeps=float(np.median(sweeps)),
        apps_without_sampled_row_by_sweep={k: v for k, v in no_early.items() if v}), indent=1) + "\n")
    print("saved", args.out)


if __name__ == "__main__":
    main()
