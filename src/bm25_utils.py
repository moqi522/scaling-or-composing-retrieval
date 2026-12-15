"""BM25 scoring with Anserini-style parameters (k1=0.9, b=0.4)."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from beir_utils import CACHE_ROOT, evaluate_scores, load_dataset

TOKEN_RE = re.compile(r"[a-z0-9]+")
SCORES_DIR = CACHE_ROOT / "scores"
META_DIR = Path(os.environ.get("ARIS_PROJECT", str(Path(__file__).resolve().parents[1]))) / "results" / "meta"

# Lucene EnglishAnalyzer-style stopword list (the 33-word default set).
STOPWORDS = set("a an and are as at be but by for if in into is it no not of on or "
                "such that the their then there these they this to was will with".split())
_STEMMER = None


def _stemmer():
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import PorterStemmer
        _STEMMER = PorterStemmer()
    return _STEMMER


def tokenize(text: str):
    st = _stemmer()
    return [st.stem(w) for w in TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]


def compute_bm25(dataset: str, force: bool = False, k1: float = 0.9, b: float = 0.4):
    from rank_bm25 import BM25Okapi

    out = SCORES_DIR / dataset / "bm25.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force:
        return out
    doc_ids, doc_texts, qids, qtexts, qrels = load_dataset(dataset)
    t0 = time.time()
    corpus_tokens = [tokenize(t) for t in doc_texts]
    bm25 = BM25Okapi(corpus_tokens, k1=k1, b=b)
    t_tok = time.time() - t0
    q_tokens = [tokenize(q) for q in qtexts]
    t0 = time.time()
    rows = np.zeros((len(qids), len(doc_ids)), dtype=np.float32)
    for i, toks in enumerate(q_tokens):
        rows[i] = bm25.get_scores(toks)
    t_score = time.time() - t0
    np.save(out, rows.astype(np.float16))
    # Evaluate on the stored float16 scores promoted to float32, which is the
    # exact path used by analyze.py / run_rerank.py (consistent tie-breaking).
    stored = np.load(out).astype(np.float32)
    res = evaluate_scores(stored, doc_ids, qids, qrels)
    meta = {
        "dataset": dataset, "model": "bm25", "k1": k1, "b": b,
        "n_docs": len(doc_ids), "n_queries": len(qids),
        "tokenize_time_s": round(t_tok, 2), "score_time_s": round(t_score, 2),
        "query_ms_per_query": round(1000 * t_score / max(1, len(qids)), 3),
        "params_m": 0.0,
    }
    META_DIR.mkdir(parents=True, exist_ok=True)
    with open(META_DIR / f"{dataset}__bm25.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(META_DIR / f"{dataset}__bm25.eval.json", "w", encoding="utf-8") as f:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()},
                  f, indent=2)
    print(f"[{dataset}/bm25] n={len(qids)}q/{len(doc_ids)}d nDCG@10={res['ndcg@10']:.4f} "
          f"R@100={res['recall@100']:.4f} (tok {t_tok:.1f}s, score {t_score:.1f}s)", flush=True)
    return out
