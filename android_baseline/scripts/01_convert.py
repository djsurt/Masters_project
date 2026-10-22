"""Stream the two Android PCB zips into per-app Parquet files.

Usage: python 01_convert.py test   # 200 files (100/class, seed 0), prints projected total size
       python 01_convert.py full   # every remaining file (already-converted files are skipped)

Per-file results are cached as JSON under out/manifest/ so reruns resume and 02_build_tables.py
can aggregate them into apps.csv / exclusions.csv.
"""
import hashlib
import io
import json
import random
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "android_documented_dataset" / "dataset"
OUT = ROOT / "out"
ZIPS = {
    "benign": DATA / "benign_pcb_dataset_1612.zip",
    "malware": DATA / "malware_pcb_dataset_2623.zip",
}
EXCLUDED_APPS = {"com.ihandysoft.ledflashlight.mini": "app name appears in both classes (benign and malware)"}
CONST_COLS = json.loads((ROOT / "config" / "constant_columns.json").read_text())["columns"]
N_COLS = 121
PID_POS, TGID_POS = 0, 26  # position 26 is labelled task_struct_policy but holds the thread-group id
_zf = {}


def zipfile_for(label):
    if label not in _zf:
        _zf[label] = zipfile.ZipFile(ZIPS[label])
    return _zf[label]


def parse_rows(data):
    """Return (df, kept_row_idx, n_data_rows, dropped_rows). dropped_rows = [(idx, reason, text)]."""
    try:
        df = pd.read_csv(io.BytesIO(data), skipinitialspace=True, dtype=np.float64)
        if df.shape[1] == N_COLS and not df.isna().any().any():
            return df, np.arange(len(df)), len(df), []
    except (ValueError, pd.errors.ParserError):
        pass
    lines = data.split(b"\n")
    header, body = lines[0], lines[1:]
    if body and body[-1] == b"":
        body.pop()
    good, idx, dropped = [], [], []
    for i, raw in enumerate(body):
        line = raw.rstrip(b"\r")
        parts = line.split(b",")
        if len(parts) != N_COLS:
            dropped.append((i, f"field count {len(parts)} != {N_COLS}", line[:80].decode("latin-1")))
            continue
        try:
            [float(p) for p in parts]
        except ValueError:
            dropped.append((i, "empty or non-numeric cell", line[:80].decode("latin-1")))
            continue
        good.append(line)
        idx.append(i)
    df = pd.read_csv(io.BytesIO(header + b"\n" + b"\n".join(good) + b"\n"),
                     skipinitialspace=True, dtype=np.float64)
    return df, np.array(idx, dtype=np.int64), len(body), dropped


def convert_one(job):
    label, member = job
    app_id = Path(member).name[:-4]
    mpath = OUT / "manifest" / label / f"{app_id}.json"
    if mpath.exists():
        return json.loads(mpath.read_text())
    data = zipfile_for(label).read(member)
    rec = dict(app_id=app_id, label=label, csv_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
               status="converted", reason="", n_data_rows=0, n_rows=0, n_threads=0, n_procs=0,
               parquet_bytes=0, dropped_rows=[], const_values={})
    if app_id in EXCLUDED_APPS:
        rec.update(status="excluded", reason=EXCLUDED_APPS[app_id])
    else:
        df, idx, n_data, dropped = parse_rows(data)
        rec.update(n_data_rows=n_data, dropped_rows=dropped)
        cols = [c.strip() for c in df.columns]
        if len(df) == 0:
            rec.update(status="excluded", reason="empty file (header only, no data rows)")
        else:
            df.columns = cols
            assert len(set(cols)) == N_COLS and set(CONST_COLS) <= set(cols), app_id
            rec["const_values"] = {c: sorted(set(df[c].unique().tolist())) for c in CONST_COLS}
            pcb = df["PCB_count"].to_numpy()
            sweep = np.clip(np.cumsum(pcb == 0) - 1, 0, None).astype(np.int32)  # snapshot index
            drop = set(CONST_COLS) | {"PCB_count"} | {cols[PID_POS], cols[TGID_POS]}
            feats = [c for c in cols if c not in drop]
            pid = df[cols[PID_POS]].to_numpy().astype(np.int64)
            tgid = df[cols[TGID_POS]].to_numpy().astype(np.int64)
            n = len(df)
            arrays = {"app_id": pa.array(np.full(n, app_id)), "label": pa.array(np.full(n, label)),
                      "pid": pa.array(pid), "tgid": pa.array(tgid),
                      "row_idx": pa.array(idx.astype(np.int32)), "sweep": pa.array(sweep)}
            arrays.update({c: pa.array(df[c].to_numpy().astype(np.float32)) for c in feats})
            table = pa.table(arrays).replace_schema_metadata({
                "tgid_source": f"column position {TGID_POS} (header says '{cols[TGID_POS]}') - header uncertain",
                "task_struct_tgid_note": "column position 28 keeps its original name; header uncertain",
                "row_idx": "0-based data-line index in the original CSV"})
            path = OUT / "parquet" / label / f"{app_id}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path, compression="zstd", compression_level=3, use_dictionary=False)
            rec.update(n_rows=n, n_threads=int(len(np.unique(pid))), n_procs=int(len(np.unique(tgid))),
                       parquet_bytes=path.stat().st_size, features=feats, sweeps=int(sweep.max()) + 1)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(rec))
    return rec


def all_jobs():
    return [(lab, n) for lab, z in ZIPS.items()
            for n in sorted(zipfile.ZipFile(z).namelist()) if n.endswith(".csv")]


def run(jobs):
    recs = []
    with Pool(6) as p:
        for k, r in enumerate(p.imap_unordered(convert_one, jobs, chunksize=4)):
            recs.append(r)
            if k % 200 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    return recs


if __name__ == "__main__":
    jobs = all_jobs()
    if sys.argv[1] == "test":
        rng = random.Random(0)
        sel = [j for lab in ZIPS for j in rng.sample([j for j in jobs if j[0] == lab], 100)]
        recs = [r for r in run(sel) if r["status"] == "converted"]
        csv_b = sum(r["csv_bytes"] for r in recs)
        pq_b = sum(r["parquet_bytes"] for r in recs)
        rows = sum(r["n_rows"] for r in recs)
        total_csv = {lab: sum(i.file_size for i in zipfile.ZipFile(z).infolist()
                              if i.filename.endswith(".csv")) for lab, z in ZIPS.items()}
        ratio = pq_b / csv_b
        print(f"test: {len(recs)} converted files, {csv_b/1e9:.2f} GB csv -> {pq_b/1e6:.1f} MB parquet "
              f"(ratio {ratio:.4f}, {pq_b/rows:.1f} B/row)")
        print(f"projected total: {sum(total_csv.values())*ratio/1e9:.2f} GB "
              f"(from {sum(total_csv.values())/1e9:.1f} GB of CSV)")
    else:
        recs = run(jobs)
        print("converted", sum(r["status"] == "converted" for r in recs), "excluded",
              sum(r["status"] == "excluded" for r in recs),
              "parquet GB", sum(r["parquet_bytes"] for r in recs) / 1e9)
