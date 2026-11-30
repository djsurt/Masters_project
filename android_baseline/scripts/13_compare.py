"""Paired comparisons of the K200 runs from 12_transformer.py (no training).

Per-fold row/app F1 differences, and a paired bootstrap over apps (2,000 resamples, seed 0) for the
difference in app vote accuracy. Each app is tested once in the app-disjoint folds, so apps are the
resampling unit. The interval covers app sampling only, not training randomness (one seed per run).

    .venv/bin/python android_baseline/scripts/13_compare.py
"""
import pandas as pd, numpy as np, json, glob
from sklearn.metrics import f1_score
R=str(__import__("pathlib").Path(__file__).resolve().parents[1])+"/out/transformer/K200"
def load(name):
    d=pd.concat([pd.read_parquet(f,columns=["app_id","label","fold","pred"]) for f in sorted(glob.glob(f"{R}/{name}/fold*/predictions.parquet"))])
    d["y"]=(d.label=="malware").astype(int)
    a=d.groupby(["fold","app_id"]).agg(y=("y","first"),m=("pred","mean")).reset_index()
    a["vote"]=(a.m>=0.5).astype(int); a["ok"]=(a.vote==a.y).astype(int)
    rowf1=d.groupby("fold").apply(lambda g:f1_score(g.y,g.pred)).values
    appf1=a.groupby("fold").apply(lambda g:f1_score(g.y,g.vote)).values
    return a.set_index(["fold","app_id"]), rowf1, appf1
names=["lightgbm_group_raw","rf_group_raw","transformer_group_log","transformer_group_minmax"]
for n in [250,500,1000,2000]: names+= [f"lightgbm_group_raw_n{n}",f"rf_group_raw_n{n}",f"transformer_group_minmax_n{n}"]
names+=["lightgbm_row_raw","transformer_row_minmax"]
L={n:load(n) for n in names}
print(f"{'run':32s} rowF1   appF1   appAcc  napps")
for n,(a,r,f) in L.items(): print(f"{n:32s} {r.mean():.4f} {f.mean():.4f} {a.ok.mean():.4f} {len(a)}")
rng=np.random.default_rng(0)
def cmp(x,y):
    a,ra,fa=L[x]; b,rb,fb=L[y]; j=a[["ok"]].join(b[["ok"]],rsuffix="_b",how="inner")
    d=(j.ok-j.ok_b).values; bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print(f"{x} - {y}: rowF1 diffs/fold {np.round(ra-rb,4)} | appF1 diffs {np.round(fa-fb,4)} | appAcc diff {d.mean()*100:+.2f} pts CI [{np.percentile(bs,2.5)*100:+.2f},{np.percentile(bs,97.5)*100:+.2f}] (only-x-right {((j.ok==1)&(j.ok_b==0)).sum()}, only-y-right {((j.ok==0)&(j.ok_b==1)).sum()}, n {len(d)})")
for x,y in [("lightgbm_group_raw","transformer_group_log"),("lightgbm_group_raw","transformer_group_minmax"),("rf_group_raw","transformer_group_log"),("lightgbm_group_raw","rf_group_raw"),("transformer_group_log","transformer_group_minmax")]+[(f"transformer_group_minmax_n{n}",f"lightgbm_group_raw_n{n}") for n in [250,500,1000,2000]]+[(f"transformer_group_minmax_n{n}",f"rf_group_raw_n{n}") for n in [250,500]]:
    cmp(x,y)
for n in ["transformer_group_log","transformer_group_minmax","transformer_row_minmax"]+[f"transformer_group_minmax_n{k}" for k in [250,500,1000,2000]]:
    be=[json.load(open(f))["best_epoch"] for f in sorted(glob.glob(f"{R}/{n}/fold*/metrics.json"))]
    ep=[len(pd.read_csv(f)) for f in sorted(glob.glob(f"{R}/{n}/fold*/history.csv"))]
    print(n,"best epoch",be,"epochs run",ep)
