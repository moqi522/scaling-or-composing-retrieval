"""Cross-encoder reranking over the top-k candidates of a base retriever/ensemble.

Usage:
    python scripts/run_rerank.py --datasets scifact nfcorpus --bases bgebase e5base+bgebase --k 50
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beir_utils import (DATASETS, evaluate_rankings, load_dataset, topk_from_scores)  # noqa: E402
from encoders import RERANKERS, resolve_model_path  # noqa: E402
from fusion import fused_scores  # noqa: E402

CACHE = Path(os.environ.get("ARIS_CACHE", r"D:\aris\cache")) / "scores"
OUT = ROOT / "results" / "rerank"
OUT.mkdir(parents=True, exist_ok=True)
PQ = ROOT / "results" / "per_query"
PQ.mkdir(parents=True, exist_ok=True)
TAB = ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)


def base_scores(ds: str, base: str) -> np.ndarray:
    parts = base.split("+")
    if len(parts) == 1:
        return np.load(CACHE / ds / f"{parts[0]}.npy").astype(np.float32)
    S = [np.load(CACHE / ds / f"{p}.npy").astype(np.float32) for p in parts]
    return fused_scores(S, [1.0] * len(S), norm="z")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--bases", nargs="+", default=["bgebase", "e5base+bgebase"])
    ap.add_argument("--reranker", default="ce-minilm")
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()

    from sentence_transformers import CrossEncoder

    spec = RERANKERS[args.reranker]
    path = resolve_model_path(spec["hf"])
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ce = CrossEncoder(path, device=device, max_length=spec["max_len"])

    rows = []
    for ds in args.datasets:
        if not (CACHE / ds).exists():
            continue
        doc_ids, doc_texts, qids, qtexts, qrels = load_dataset(ds)
        for base in args.bases:
            files = [CACHE / ds / f"{p}.npy" for p in base.split("+")]
            if not all(f.exists() for f in files):
                print(f"skip {ds}/{base}: missing scores", flush=True)
                continue
            out_path = OUT / f"{ds}__{base}__{args.reranker}__k{args.k}.npy"
            if out_path.exists():
                print(f"exists {out_path.name}", flush=True)
                continue
            S = base_scores(ds, base)
            # Derive candidates from the same top-100 ranking used to fill the
            # tail, so ties cannot make the candidate and tail sets inconsistent.
            base_top = topk_from_scores(S, 100)
            cand = base_top[:, : min(args.k, base_top.shape[1])]  # (nq, k)
            t0 = time.time()
            nq = len(qids)
            rankings = []
            batch_q = 64
            for start in range(0, nq, batch_q):
                end = min(nq, start + batch_q)
                pairs = []
                for i in range(start, end):
                    q = qtexts[i]
                    for j in cand[i]:
                        pairs.append((q, doc_texts[j]))
                scores = ce.predict(pairs, batch_size=spec["batch"], show_progress_bar=False)
                scores = np.asarray(scores).reshape(end - start, args.k)
                for r in range(end - start):
                    order = np.argsort(-scores[r])
                    ranked = [int(cand[start + r, j]) for j in order]
                    rankings.append(ranked)
            dt = time.time() - t0
            # Build full top-100 rankings: reranked candidates first, then the
            # remainder of the base ranking (top-100) excluding candidates.
            base_top = topk_from_scores(S, 100)
            full_rankings = []
            for i in range(nq):
                seen = set(int(j) for j in rankings[i])
                rest = [int(j) for j in base_top[i] if int(j) not in seen]
                full_rankings.append(rankings[i] + rest[: max(0, 100 - len(rankings[i]))])
                full_rankings[i] = full_rankings[i][:100]
            idx_dtype = np.int32
            arr = np.array(full_rankings, dtype=idx_dtype)
            np.save(out_path, arr)
            # Evaluate.
            id_lists = [[str(doc_ids[j]) for j in row] for row in full_rankings]
            res = evaluate_rankings(id_lists, qids, qrels)
            np.save(PQ / f"{ds}__rerank__{base}__{args.reranker}__k{args.k}.npy",
                    np.asarray(res["per_query_ndcg@10"], dtype=np.float32))
            row = {"dataset": ds, "base": base, "reranker": args.reranker, "k": args.k,
                   "n_pairs": nq * args.k, "time_s": round(dt, 1),
                   "ndcg@10": round(res["ndcg@10"], 4),
                   "recall@100": round(res["recall@100"], 4),
                   "mrr@10": round(res["mrr@10"], 4)}
            rows.append(row)
            print(f"[{ds} | {base} | top{args.k}] nDCG@10={res['ndcg@10']:.4f} "
                  f"R@100={res['recall@100']:.4f} ({nq*args.k} pairs, {dt:.1f}s)", flush=True)

    # Append to CSV.
    csv_path = TAB / "rerank.csv"
    existing = []
    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    # Replace rows with same key.
    key = lambda r: (r["dataset"], r["base"], r["reranker"], str(r["k"]))
    merged = {key(r): r for r in existing}
    for r in rows:
        merged[key(r)] = r
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "base", "reranker", "k", "n_pairs",
                                          "time_s", "ndcg@10", "recall@100", "mrr@10"])
        w.writeheader()
        for r in merged.values():
            w.writerow(r)


if __name__ == "__main__":
    main()
