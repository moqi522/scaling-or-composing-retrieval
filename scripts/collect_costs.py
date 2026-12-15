"""Aggregate measured encoding costs from results/meta into costs.csv."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "results" / "meta"
TAB = ROOT / "results" / "tables"
DATASETS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs"]
MODELS = ["bm25", "minilm", "e5small", "bgesmall", "e5base", "bgebase", "bgelarge"]

rows = []
for ds in DATASETS:
    for m in MODELS:
        p = META / f"{ds}__{m}.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        if m == "bm25":
            sec_per_1k = None
            ms_per_query = j.get("query_ms_per_query")
            doc_time = j.get("tokenize_time_s")
        else:
            doc_time = j.get("doc_encode_time_s")
            sec_per_1k = round(1000.0 * doc_time / j["n_docs"], 2) if doc_time else None
            ms_per_query = j.get("query_ms_per_query")
        rows.append({
            "dataset": ds, "model": m, "params_m": j.get("params_m"),
            "n_docs": j["n_docs"], "n_queries": j["n_queries"],
            "doc_encode_time_s": doc_time,
            "sec_per_1k_docs": sec_per_1k,
            "query_encode_time_s": j.get("query_encode_time_s"),
            "ms_per_query": ms_per_query,
            "device": j.get("device", ""),
        })

with open(TAB / "costs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# Print model-level averages over datasets.
import numpy as np
for m in MODELS:
    sub = [r for r in rows if r["model"] == m]
    if not sub:
        continue
    s = [r["sec_per_1k_docs"] for r in sub if r["sec_per_1k_docs"] is not None]
    q = [r["ms_per_query"] for r in sub if r["ms_per_query"] is not None]
    print(f"{m:8s} params={sub[0]['params_m']:>6} sec/1k docs={np.mean(s) if s else float('nan'):8.2f} "
          f"ms/query={np.mean(q):7.2f}  (n={len(sub)})")
