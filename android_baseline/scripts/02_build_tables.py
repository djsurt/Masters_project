"""Aggregate out/manifest into apps.csv, exclusions.csv and features.json; print class counts."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CONST = json.loads((ROOT / "config" / "constant_columns.json").read_text())["columns"]
recs = [json.loads(p.read_text()) for p in sorted((OUT / "manifest").glob("*/*.json"))]

excl = []  # kind, label, app_id, name, row_idx, reason, detail
for c in CONST:
    excl.append(("column", "", "", c, "", "constant across all retained files", ""))
excl.append(("column", "", "", "PCB_count", "", "per-row counter: 0,1,2,... within each snapshot sweep, resets to 0", ""))
excl.append(("column_to_metadata", "", "", "task_struct_pid", "", "identifier, kept as metadata 'pid'", ""))
excl.append(("column_to_metadata", "", "", "task_struct_policy", "", "position 26 holds thread-group id (header uncertain), kept as metadata 'tgid'", ""))
for r in recs:
    if r["status"] == "excluded":
        excl.append(("file", r["label"], r["app_id"], "", "", r["reason"], r["sha256"][:16]))
    for idx, why, text in r["dropped_rows"]:
        excl.append(("row", r["label"], r["app_id"], "", idx, why, text))
with open(OUT / "exclusions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kind", "label", "app_id", "column", "row_idx", "reason", "detail"])
    w.writerows(excl)

# constants must really be constant, with one value across all files
vals = defaultdict(set)
for r in recs:
    for c, v in r["const_values"].items():
        vals[c].update(v)
bad = {c: v for c, v in vals.items() if len(v) > 1}
print("constant-column check:", "OK" if not bad else bad)

kept = [r for r in recs if r["status"] == "converted"]
hash_labels = defaultdict(set)
for r in kept:
    r["group_key"] = r["sha256"][:16]
    hash_labels[r["group_key"]].add(r["label"])
assert all(len(v) == 1 for v in hash_labels.values()), "identical content across classes"
with open(OUT / "apps.csv", "w", newline="") as f:
    cols = ["app_id", "label", "group_key", "n_rows", "n_threads", "n_procs", "sweeps", "csv_bytes", "parquet_bytes"]
    w = csv.DictWriter(f, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(kept)
feats = kept[0]["features"]
assert all(r["features"] == feats for r in kept)
json.dump({"n_features": len(feats), "features": feats,
           "header_uncertain": {"task_struct_policy (position 26)": "holds the thread-group id; used as metadata 'tgid', not renamed",
                                "task_struct_tgid (position 28)": "kept as a feature under its original name; contents look like small ints (e.g. 1, 59)"}},
          open(OUT / "features.json", "w"), indent=1)

print("exclusion rows by kind/reason:")
for k, n in Counter((e[0], e[5][:50]) for e in excl if e[0] in ("file", "row")).items():
    print("  ", k, n)
print("data rows read:", sum(r["n_data_rows"] for r in recs), " rows kept:", sum(r["n_rows"] for r in kept))
for lab in ("benign", "malware"):
    a = [r for r in kept if r["label"] == lab]
    print(f"{lab}: apps (files) {len(a)}, distinct group keys {len({r['group_key'] for r in a})}, rows {sum(r['n_rows'] for r in a)}")
print("features:", len(feats))
