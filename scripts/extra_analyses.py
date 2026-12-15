"""Extra analyses requested by the independent reviews:
- RRF for sparse-dense hybrids
- strength-gap threshold sensitivity
- per-query rerank gain predictors
- query filtering counts
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beir_utils import DATASETS, evaluate_scores, load_dataset, topk_from_scores, ndcg_at_k  # noqa: E402
from fusion import fused_scores, normalize  # noqa: E402

CACHE = Path(os.environ.get("ARIS_CACHE", r"D:\aris\cache")) / "scores"
TAB = ROOT / "results" / "tables"
PQ = ROOT / "results" / "per_query"

DS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs"]

print("=== 1) RRF for sparse-dense hybrids ===")
rows = []
for ds in DS:
    doc_ids, _, qids, _, qrels = load_dataset(ds)
    S = {m: np.load(CACHE / ds / f"{m}.npy").astype(np.float32)
         for m in ["bm25", "e5base", "bgebase"]}
    def rrf1(s):
        return normalize(s, "rank")
    r_single = rrf1(S["bm25"]) + rrf1(S["bgebase"])
    r_pair = rrf1(S["bm25"]) + rrf1(S["e5base"]) + rrf1(S["bgebase"])
    ev1 = evaluate_scores(r_single, doc_ids, qids, qrels)["ndcg@10"]
    ev2 = evaluate_scores(r_pair, doc_ids, qids, qrels)["ndcg@10"]
    rows.append({"dataset": ds, "rrf_bm25+bgebase": ev1, "rrf_bm25+e5base+bgebase": ev2})
rrf = pd.DataFrame(rows)
rrf.to_csv(TAB / "rrf_hybrids.csv", index=False)
print(rrf.round(4).to_string(index=False))
print("macro:", rrf.drop(columns="dataset").mean().round(4).to_dict())

print("\n=== 2) threshold sensitivity (complementarity) ===")
c = pd.read_csv(TAB / "complementarity.csv")
for thr in [0.02, 0.03, 0.04, 0.05]:
    close = c[c["acc_gap"] < thr]
    far = c[c["acc_gap"] >= thr]
    print(f"cut {thr:.2f}: close n={len(close)} meanD={close['delta_fused_minus_best'].mean():+.4f} "
          f"pos={int((close['delta_fused_minus_best']>0).sum())}/{len(close)} | "
          f"far n={len(far)} meanD={far['delta_fused_minus_best'].mean():+.4f} "
          f"pos={int((far['delta_fused_minus_best']>0).sum())}/{len(far)}")

print("\n=== 3) per-query rerank gain predictors ===")
rr_rows = []
for ds in DS:
    base = np.load(PQ / f"{ds}__single__bgebase.npy")
    rr = np.load(PQ / f"{ds}__rerank__bgebase__ce-minilm__k50.npy")
    delta = rr - base
    _, _, _, qtexts, _ = load_dataset(ds)
    # query lengths in tokens (whitespace approximation for ids order = qids order)
    qlen = np.array([len(t.split()) for t in qtexts])
    r_ndcg = stats.pearsonr(base, delta)[0] if base.std() > 0 and delta.std() > 0 else 0.0
    r_len = stats.pearsonr(qlen, delta)[0] if qlen.std() > 0 and delta.std() > 0 else 0.0
    # fraction of queries where rerank helps
    rr_rows.append({"dataset": ds, "mean_delta": delta.mean(),
                    "frac_help": (delta > 1e-9).mean(),
                    "frac_base_zero": (base < 1e-9).mean(),
                    "mean_delta_base_zero": delta[base < 1e-9].mean() if (base < 1e-9).any() else np.nan,
                    "mean_delta_base_pos": delta[base > 1e-9].mean() if (base > 1e-9).any() else np.nan,
                    "corr_delta_basendcg": r_ndcg, "corr_delta_qlen": r_len,
                    "mean_qlen": qlen.mean()})
rrdf = pd.DataFrame(rr_rows)
rrdf.to_csv(TAB / "rerank_predictors.csv", index=False)
print(rrdf.round(3).to_string(index=False))

print("\n=== 4) query filtering counts ===")
for ds in DS:
    root = Path(os.environ.get("BEIR_ROOT", r"D:\aris\data\beir")) / ds
    n_q = sum(1 for _ in open(root / "queries.jsonl", encoding="utf-8"))
    _, _, qids, _, qrels = load_dataset(ds)
    print(f"{ds}: raw queries={n_q}, kept test queries={len(qids)}")

print("\n=== 5) BM25+CE per-dataset significance ===")
b = pd.read_csv(TAB / "bootstrap.csv")
print(b[b["comparison"] == "bm25 vs CE-rerank(bm25,k50)"][["dataset", "delta", "ci_low", "ci_high", "p"]].to_string(index=False))

print("\n=== 6) BGE-large hybrid / ensemble (3 datasets) ===")
h = pd.read_csv(TAB / "hybrids.csv")
print(h[(h["target"] == "bgelarge") & (np.isclose(h["w_bm25"], 0.1))][["dataset", "ndcg@10", "recall@100"]].to_string(index=False))
e = pd.read_csv(TAB / "ensembles.csv")
sub = e[e["combo"].str.contains("bgelarge")].sort_values("ndcg@10", ascending=False)
print(sub.head(8)[["combo", "dataset", "params_m", "ndcg@10"]].to_string(index=False))

print("\n=== 7) weighted RRF hybrids (fair RRF control) ===")
rrf_rows = []
for ds in DS:
    doc_ids, _, qids, _, qrels = load_dataset(ds)
    S = {m: np.load(CACHE / ds / f"{m}.npy").astype(np.float32)
         for m in ["bm25", "e5base", "bgebase"]}
    rb = normalize(S["bm25"], "rank")
    r1 = normalize(S["bgebase"], "rank")
    r2 = normalize(S["e5base"], "rank") + r1
    for wb in [0.0, 0.1, 0.2, 0.3, 0.5]:
        s1 = wb * rb + (1 - wb) * r1
        s2 = wb * rb + (1 - wb) * r2
        rrf_rows.append({"dataset": ds, "wb": wb,
                         "rrf_single": evaluate_scores(s1, doc_ids, qids, qrels)["ndcg@10"],
                         "rrf_pair": evaluate_scores(s2, doc_ids, qids, qrels)["ndcg@10"]})
rrfdf = pd.DataFrame(rrf_rows)
rrfdf.to_csv(TAB / "rrf_hybrid_weighted.csv", index=False)
print(rrfdf.groupby("wb")[["rrf_single", "rrf_pair"]].mean().round(4).to_string())
