"""Score normalisation, fusion and ranking utilities."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from beir_utils import topk_from_scores


def normalize(scores: np.ndarray, method: str = "z") -> np.ndarray:
    """Per-query score normalisation.

    z      : (s - mean) / std over the whole corpus
    minmax : (s - min) / (max - min)
    rank   : reciprocal rank 1/(60 + rank), rank starting at 1
    borda  : rank percentile in [0, 1]
    none   : raw scores
    """
    s = scores.astype(np.float32, copy=False)
    if method == "none":
        return s
    if method == "z":
        mu = s.mean(axis=1, keepdims=True)
        sd = s.std(axis=1, keepdims=True)
        return (s - mu) / (sd + 1e-9)
    if method == "minmax":
        lo = s.min(axis=1, keepdims=True)
        hi = s.max(axis=1, keepdims=True)
        return (s - lo) / (hi - lo + 1e-9)
    if method == "rank":
        out = np.zeros_like(s)
        n = s.shape[1]
        order = np.argsort(-s, axis=1)
        rows = np.arange(s.shape[0])[:, None]
        # assign 1/(60+rank) only to top-1000 to keep it sparse/fast
        k = min(n, 1000)
        ranks = np.arange(k)[None, :] + 1
        out[rows, order[:, :k]] = 1.0 / (60.0 + ranks)
        return out
    if method == "borda":
        out = np.zeros_like(s)
        order = np.argsort(-s, axis=1)
        rows = np.arange(s.shape[0])[:, None]
        ranks = np.empty_like(order)
        ranks[rows, order] = np.arange(s.shape[1])[None, :]
        out = 1.0 - ranks / max(1, s.shape[1] - 1)
        return out
    raise ValueError(f"unknown normalisation: {method}")


def fused_scores(score_list: Sequence[np.ndarray], weights: Sequence[float],
                 norm: str = "z") -> np.ndarray:
    assert len(score_list) == len(weights)
    out = None
    for s, w in zip(score_list, weights):
        if w == 0:
            continue
        z = normalize(s, norm)
        out = w * z if out is None else out + w * z
    if out is None:
        raise ValueError("all weights are zero")
    return out


def rankings_from_scores(scores: np.ndarray, doc_ids: List[str], k: int = 100) -> List[List[str]]:
    top = topk_from_scores(scores, k)
    return [[doc_ids[j] for j in row] for row in top]
