"""Utilities for loading BEIR-format datasets and computing retrieval metrics.

Only the Python standard library and numpy are required.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BEIR_ROOT = Path(os.environ.get("BEIR_ROOT", r"D:\aris\data\beir"))
CACHE_ROOT = Path(os.environ.get("ARIS_CACHE", r"D:\aris\cache"))

DATASETS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs"]


def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_qrels(dataset: str, split: str = "test") -> Dict[str, Dict[str, int]]:
    """Load qrels for the official BEIR test split."""
    qdir = BEIR_ROOT / dataset / "qrels"
    qrels: Dict[str, Dict[str, int]] = {}
    path = qdir / f"{split}.tsv"
    if not path.exists():
        # Fall back to the only available file (e.g. arguana has only test.tsv).
        candidates = sorted(qdir.glob("*.tsv"))
        if not candidates:
            raise FileNotFoundError(f"No qrels files in {qdir}")
        path = candidates[0]
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, docid, rel = parts[0], parts[1], int(float(parts[2]))
            if rel > 0:
                qrels.setdefault(qid, {})[docid] = rel
    return qrels


def load_dataset(dataset: str, split: str = "test"):
    """Return (doc_ids, doc_texts, query_ids, query_texts, qrels) for a BEIR dataset.

    Documents and queries are ordered as in corpus.jsonl / queries.jsonl; queries
    without any positive judgment in the split are dropped.
    """
    root = BEIR_ROOT / dataset
    corpus = _read_jsonl(root / "corpus.jsonl")
    queries = _read_jsonl(root / "queries.jsonl")
    qrels = load_qrels(dataset, split=split)

    doc_ids = [str(d["_id"]) for d in corpus]
    doc_texts = [(d.get("title") or "") + (" " if d.get("title") else "") + (d.get("text") or "")
                 for d in corpus]
    query_ids = []
    query_texts = []
    for q in queries:
        qid = str(q["_id"])
        if qid in qrels:
            query_ids.append(qid)
            query_texts.append(q["text"])
    return doc_ids, doc_texts, query_ids, query_texts, qrels


# ---------------------------------------------------------------------------
# Metrics (BEIR convention: graded nDCG with gain 2^rel - 1)
# ---------------------------------------------------------------------------

def dcg(gains: List[float]) -> float:
    return float(sum(g / np.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked_ids: List[str], rel: Dict[str, int], k: int = 10) -> float:
    gains = [float(2 ** rel.get(d, 0) - 1) for d in ranked_ids[:k]]
    dcg_val = dcg(gains)
    ideal = sorted((2 ** r - 1 for r in rel.values()), reverse=True)[:k]
    idcg = dcg([float(x) for x in ideal])
    return dcg_val / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids: List[str], rel: Dict[str, int], k: int = 100) -> float:
    rel_ids = {d for d, r in rel.items() if r > 0}
    if not rel_ids:
        return 0.0
    hit = sum(1 for d in ranked_ids[:k] if d in rel_ids)
    return hit / len(rel_ids)


def mrr_at_k(ranked_ids: List[str], rel: Dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked_ids[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def topk_from_scores(scores: np.ndarray, k: int = 100) -> np.ndarray:
    """Return (nq, k) column indices of the top-k entries per row (descending)."""
    nq, nd = scores.shape
    k = min(k, nd)
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    # Sort the selected entries by descending score.
    rows = np.arange(nq)[:, None]
    order = np.argsort(-scores[rows, idx], axis=1)
    return idx[rows, order]


def evaluate_scores(scores: np.ndarray, doc_ids: List[str], query_ids: List[str],
                    qrels: Dict[str, Dict[str, int]], k_ndcg: int = 10,
                    k_recall: int = 100) -> Dict[str, float]:
    """Compute macro-averaged nDCG@k, Recall@k and MRR@k from a score matrix."""
    top = topk_from_scores(scores, max(k_recall, k_ndcg))
    nd, rc, mr = [], [], []
    for i, qid in enumerate(query_ids):
        ranked = [doc_ids[j] for j in top[i]]
        nd.append(ndcg_at_k(ranked, qrels[qid], k_ndcg))
        rc.append(recall_at_k(ranked, qrels[qid], k_recall))
        mr.append(mrr_at_k(ranked, qrels[qid], k_ndcg))
    return {"ndcg@10": float(np.mean(nd)), "recall@100": float(np.mean(rc)),
            "mrr@10": float(np.mean(mr)), "n_queries": len(query_ids),
            "per_query_ndcg@10": np.asarray(nd)}


def evaluate_rankings(rankings: List[List[str]], query_ids: List[str],
                      qrels: Dict[str, Dict[str, int]], k_ndcg: int = 10,
                      k_recall: int = 100) -> Dict[str, float]:
    nd, rc, mr = [], [], []
    for i, qid in enumerate(query_ids):
        ranked = rankings[i]
        nd.append(ndcg_at_k(ranked, qrels[qid], k_ndcg))
        rc.append(recall_at_k(ranked, qrels[qid], k_recall))
        mr.append(mrr_at_k(ranked, qrels[qid], k_ndcg))
    return {"ndcg@10": float(np.mean(nd)), "recall@100": float(np.mean(rc)),
            "mrr@10": float(np.mean(mr)), "n_queries": len(query_ids),
            "per_query_ndcg@10": np.asarray(nd)}


def paired_bootstrap(per_query_a: np.ndarray, per_query_b: np.ndarray,
                     n_boot: int = 5000, seed: int = 0):
    """Paired bootstrap test on the difference mean(a) - mean(b).

    Returns (delta, ci_low, ci_high, p_two_sided).
    """
    a = np.asarray(per_query_a, dtype=np.float64)
    b = np.asarray(per_query_b, dtype=np.float64)
    d = a - b
    n = len(d)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    delta = float(d.mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Two-sided bootstrap p-value: probability mass at or beyond 0 on both sides.
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    p = min(1.0, max(p, 1.0 / n_boot))
    return delta, float(lo), float(hi), p
