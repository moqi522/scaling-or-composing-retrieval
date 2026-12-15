"""Leave-one-dataset-out (LODO) selection of fusion weights.

For each target dataset, weights are chosen on the remaining datasets and
applied unchanged to the target.  Also reports the in-target oracle weight
(upper bound, not used for claims) and equal-weight baselines.
"""
import csv
import itertools
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beir_utils import DATASETS, evaluate_scores, load_dataset, ndcg_at_k, topk_from_scores  # noqa: E402
from fusion import fused_scores, normalize  # noqa: E402

CACHE = Path(os.environ.get("ARIS_CACHE", r"D:\aris\cache")) / "scores"
TAB = ROOT / "results" / "tables"
PQ = ROOT / "results" / "per_query"
TAB.mkdir(parents=True, exist_ok=True)
PQ.mkdir(parents=True, exist_ok=True)

BASE_MODELS = ["bm25", "minilm", "e5small", "bgesmall", "e5base", "bgebase"]
TRIO = ["minilm", "e5small", "bgesmall"]
PAIR = ["e5base", "bgebase"]


def per_query_ndcg_from_scores(scores, doc_ids, qids, qrels, k=10):
    top = topk_from_scores(scores, k)
    return np.array([ndcg_at_k([doc_ids[j] for j in top[i]], qrels[qids[i]], k)
                     for i, qid in enumerate(qids)], dtype=np.float32)


def main():
    data = {}
    for ds in DATASETS:
        if not all((CACHE / ds / f"{m}.npy").exists() for m in BASE_MODELS):
            continue
        doc_ids, _, qids, _, qrels = load_dataset(ds)
        S = {m: np.load(CACHE / ds / f"{m}.npy").astype(np.float32) for m in BASE_MODELS}
        Z = {m: normalize(S[m], "z") for m in BASE_MODELS}
        data[ds] = {"doc_ids": doc_ids, "qids": qids, "qrels": qrels, "Z": Z}
    datasets = list(data)
    print("datasets:", datasets, flush=True)
    if len(datasets) < 2:
        return

    # Config families: name -> (models, grid of weight vectors)
    configs = {}
    # 1) dense pair (e5base, bgebase): grid over w on e5base
    configs["pair"] = (PAIR, [[w, 1 - w] for w in np.round(np.arange(0, 1.01, 0.1), 2)])
    # 2) small trio: dirichlet-like grid step 0.2
    trio_grid = []
    for a in np.arange(0, 1.01, 0.2):
        for b in np.arange(0, 1.01 - a + 1e-9, 0.2):
            c = 1 - a - b
            trio_grid.append([round(float(a), 2), round(float(b), 2), round(float(c), 2)])
    configs["trio"] = (TRIO, trio_grid)
    # 3) bm25 + each dense single, and bm25 + pair / trio
    wb_grid = [round(float(w), 2) for w in np.arange(0, 0.51, 0.05)]
    for m in ["minilm", "e5small", "bgesmall", "e5base", "bgebase"]:
        configs[f"bm25+{m}"] = (["bm25", m], [[w, 1 - w] for w in wb_grid])
    configs["bm25+pair"] = (["bm25"] + PAIR, [[w] + [(1 - w) / 2] * 2 for w in wb_grid])
    configs["bm25+trio"] = (["bm25"] + TRIO, [[w] + [(1 - w) / 3] * 3 for w in wb_grid])

    rows = []
    for cname, (models, grid) in configs.items():
        # Evaluate every config on every dataset (cache per-query nDCG).
        perf = {}
        for ds in datasets:
            d = data[ds]
            for gi, ws in enumerate(grid):
                sc = sum(w * d["Z"][m] for w, m in zip(ws, models))
                pn = per_query_ndcg_from_scores(sc, d["doc_ids"], d["qids"], d["qrels"])
                perf[(ds, gi)] = pn
        for tgt in datasets:
            src = [d for d in datasets if d != tgt]
            # choose config maximizing macro-average nDCG on sources
            best_gi, best_val = None, -1
            for gi in range(len(grid)):
                val = np.mean([perf[(d, gi)].mean() for d in src])
                if val > best_val:
                    best_val, best_gi = val, gi
            lodo_pn = perf[(tgt, best_gi)]
            # oracle on target
            oracle_gi = max(range(len(grid)), key=lambda gi: perf[(tgt, gi)].mean())
            oracle_pn = perf[(tgt, oracle_gi)]
            # true equal-weight baseline over all components in the config
            # (evaluated exactly, not snapped to the search grid)
            dt = data[tgt]
            eq_ws = [1.0 / len(models)] * len(models)
            sc_eq = sum(w * dt["Z"][m] for w, m in zip(eq_ws, models))
            eq_pn = per_query_ndcg_from_scores(sc_eq, dt["doc_ids"], dt["qids"], dt["qrels"])
            # simple label-free default: w_BM25=0.1 fixed for hybrid configs,
            # equal weights for dense-only configs
            if cname.startswith("bm25+"):
                f01_ws = [0.1] + [0.9 / (len(models) - 1)] * (len(models) - 1)
                sc_f = sum(w * dt["Z"][m] for w, m in zip(f01_ws, models))
                f01_pn = per_query_ndcg_from_scores(sc_f, dt["doc_ids"], dt["qids"], dt["qrels"])
            else:
                f01_pn = eq_pn
            rows.append({
                "config": cname, "target": tgt, "n_source": len(src),
                "lodo_w": ";".join(map(str, grid[best_gi])),
                "lodo_ndcg@10": round(float(lodo_pn.mean()), 4),
                "oracle_w": ";".join(map(str, grid[oracle_gi])),
                "oracle_ndcg@10": round(float(oracle_pn.mean()), 4),
                "equal_ndcg@10": round(float(eq_pn.mean()), 4),
                "fixed01_ndcg@10": round(float(f01_pn.mean()), 4),
            })
            np.save(PQ / f"{tgt}__lodo__{cname}.npy", lodo_pn)
            np.save(PQ / f"{tgt}__oracle__{cname}.npy", oracle_pn)

    with open(TAB / "lodo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", len(rows), "rows to lodo.csv", flush=True)


if __name__ == "__main__":
    main()
