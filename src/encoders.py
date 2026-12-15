"""Dense encoder registry and scoring utilities for the retrieval budget study.

Each encoder is a sentence-transformers bi-encoder. Embeddings are L2-normalised
and retrieval scores are dot products. Score matrices are cached on disk.
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from beir_utils import (CACHE_ROOT, evaluate_scores, load_dataset)

MODELS_DIR = Path(os.environ.get("ARIS_MODELS", r"D:\aris\models"))
SCORES_DIR = CACHE_ROOT / "scores"
META_DIR = Path(os.environ.get("ARIS_PROJECT", r"D:\aris\project")) / "results" / "meta"

# Parameter counts are encoder parameters (millions), used as the budget axis.
MODELS: Dict[str, dict] = {
    "minilm": {
        "hf": "sentence-transformers/all-MiniLM-L6-v2",
        "params_m": 22.7,
        "q_prefix": "",
        "d_prefix": "",
        "max_len": 256,
        "batch": 64,
        "family": "MiniLM",
    },
    "e5small": {
        "hf": "intfloat/e5-small-v2",
        "params_m": 33.4,
        "q_prefix": "query: ",
        "d_prefix": "passage: ",
        "max_len": 512,
        "batch": 64,
        "family": "E5",
    },
    "bgesmall": {
        "hf": "BAAI/bge-small-en-v1.5",
        "params_m": 33.4,
        "q_prefix": "Represent this sentence for searching relevant passages: ",
        "d_prefix": "",
        "max_len": 512,
        "batch": 64,
        "family": "BGE",
    },
    "e5base": {
        "hf": "intfloat/e5-base-v2",
        "params_m": 109.5,
        "q_prefix": "query: ",
        "d_prefix": "passage: ",
        "max_len": 512,
        "batch": 32,
        "family": "E5",
    },
    "bgebase": {
        "hf": "BAAI/bge-base-en-v1.5",
        "params_m": 109.5,
        "q_prefix": "Represent this sentence for searching relevant passages: ",
        "d_prefix": "",
        "max_len": 512,
        "batch": 32,
        "family": "BGE",
    },
    "bgelarge": {
        "hf": "BAAI/bge-large-en-v1.5",
        "params_m": 335.1,
        "q_prefix": "Represent this sentence for searching relevant passages: ",
        "d_prefix": "",
        "max_len": 512,
        "batch": 8,
        "family": "BGE",
    },
    "qwen3emb": {
        "hf": "Qwen/Qwen3-Embedding-0.6B",
        "params_m": 595.8,
        "q_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "d_prefix": "",
        "max_len": 512,
        "batch": 16,
        "family": "Qwen3",
    },
}

RERANKERS: Dict[str, dict] = {
    "ce-minilm": {
        "hf": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "params_m": 22.7,
        "max_len": 512,
        "batch": 64,
    },
    "bge-reranker-base": {
        "hf": "BAAI/bge-reranker-base",
        "params_m": 278.0,
        "max_len": 512,
        "batch": 16,
    },
}

DOWNLOAD_TARGETS = {
    "BAAI/bge-small-en-v1.5": MODELS_DIR / "bge-small-en-v1.5",
    "intfloat/e5-base-v2": MODELS_DIR / "e5-base-v2",
    "BAAI/bge-base-en-v1.5": MODELS_DIR / "bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5": MODELS_DIR / "bge-large-en-v1.5",
    "BAAI/bge-reranker-base": MODELS_DIR / "bge-reranker-base",
    "Qwen/Qwen3-Embedding-0.6B": MODELS_DIR / "Qwen3-Embedding-0.6B",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": MODELS_DIR / "ms-marco-MiniLM-L-6-v2",
}


def resolve_model_path(hf_id: str) -> str:
    """Return a local directory for a model, using cached snapshots when present."""
    if hf_id in DOWNLOAD_TARGETS:
        d = DOWNLOAD_TARGETS[hf_id]
        if (d / "config.json").exists():
            return str(d)
    org, name = hf_id.split("/", 1)
    cand = MODELS_DIR / f"models--{org}--{name}" / "snapshots"
    if cand.exists():
        snaps = sorted(cand.iterdir())
        if snaps:
            return str(snaps[0])
    # If the HF cache is the sentence-transformers cache, this path may also match.
    alt = MODELS_DIR / f"models--{org}--{name.replace('/', '_')}"
    if alt.exists():
        return str(alt)
    # Last resort: let sentence-transformers fetch from the configured endpoint.
    return hf_id


def load_encoder(model: str, device: Optional[str] = None):
    from sentence_transformers import SentenceTransformer
    spec = MODELS[model]
    path = resolve_model_path(spec["hf"])
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {}
    if not os.path.isdir(path):
        kw["cache_folder"] = str(MODELS_DIR)
    m = SentenceTransformer(path, device=device, **kw)
    m.max_seq_length = spec["max_len"]
    return m


def encode_texts(model_name: str, texts, batch_size: Optional[int] = None,
                 use_query_prefix: bool = False):
    """Encode texts with the model's query/document prefix; returns float16 array."""
    spec = MODELS[model_name]
    enc = load_encoder(model_name)
    prefix = spec["q_prefix"] if use_query_prefix else spec["d_prefix"]
    if prefix:
        texts = [prefix + t for t in texts]
    bs = batch_size or spec["batch"]
    emb = enc.encode(texts, batch_size=bs, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True)
    return emb.astype(np.float16)


def score_path(dataset: str, model: str) -> Path:
    return SCORES_DIR / dataset / f"{model}.npy"


def compute_scores(dataset: str, model: str, force: bool = False, verbose: bool = True):
    """Compute and cache the (nq x ndocs) relevance score matrix for one (dataset, model)."""
    out = score_path(dataset, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force:
        return out
    import torch
    from sentence_transformers import SentenceTransformer

    spec = MODELS[model]
    doc_ids, doc_texts, qids, qtexts, qrels = load_dataset(dataset)
    path = resolve_model_path(spec["hf"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {}
    if not os.path.isdir(path):
        kw["cache_folder"] = str(MODELS_DIR)
    enc = SentenceTransformer(path, device=device, **kw)
    enc.max_seq_length = spec["max_len"]
    bs = spec["batch"]

    qtexts_p = [spec["q_prefix"] + t for t in qtexts] if spec["q_prefix"] else qtexts
    dtexts_p = [spec["d_prefix"] + t for t in doc_texts] if spec["d_prefix"] else doc_texts

    t0 = time.time()
    q_emb = enc.encode(qtexts_p, batch_size=bs, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    t_q = time.time() - t0
    t0 = time.time()
    d_emb = enc.encode(dtexts_p, batch_size=bs, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    t_d = time.time() - t0

    scores = (q_emb @ d_emb.T).astype(np.float16)
    np.save(out, scores)

    meta = {
        "dataset": dataset,
        "model": model,
        "hf_id": spec["hf"],
        "params_m": spec["params_m"],
        "family": spec["family"],
        "max_len": spec["max_len"],
        "n_docs": len(doc_ids),
        "n_queries": len(qids),
        "query_encode_time_s": round(t_q, 2),
        "doc_encode_time_s": round(t_d, 2),
        "query_ms_per_query": round(1000 * t_q / max(1, len(qids)), 3),
        "doc_ms_per_doc": round(1000 * t_d / max(1, len(doc_ids)), 4),
        "device": device,
        "score_dtype": "float16",
    }
    META_DIR.mkdir(parents=True, exist_ok=True)
    with open(META_DIR / f"{dataset}__{model}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    res = evaluate_scores(scores, doc_ids, qids, qrels)
    meta_eval = {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in res.items()}
    with open(META_DIR / f"{dataset}__{model}.eval.json", "w", encoding="utf-8") as f:
        json.dump(meta_eval, f, indent=2)
    if verbose:
        print(f"[{dataset}/{model}] n={len(qids)}q/{len(doc_ids)}d "
              f"nDCG@10={res['ndcg@10']:.4f} Recall@100={res['recall@100']:.4f} "
              f"(enc q {t_q:.1f}s, d {t_d:.1f}s)", flush=True)
    return out
