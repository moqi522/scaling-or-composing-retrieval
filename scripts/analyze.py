"""Evaluate all cached single retriever runs and ensemble/hybrid combinations.

Outputs CSV tables under results/tables and per-query nDCG arrays under
results/per_query (used later for paired bootstrap tests).

Usage:
    python scripts/analyze.py
"""
import csv
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beir_utils import DATASETS, evaluate_scores, load_dataset  # noqa: E402
from fusion import fused_scores  # noqa: E402

CACHE = Path(os.environ.get("ARIS_CACHE", r"D:\aris\cache")) / "scores"
TAB = ROOT / "results" / "tables"
PQ = ROOT / "results" / "per_query"
TAB.mkdir(parents=True, exist_ok=True)
PQ.mkdir(parents=True, exist_ok=True)

DENSE = ["minilm", "e5small", "bgesmall", "e5base", "bgebase", "bgelarge", "qwen3emb"]
SMALL_TRIO = ["minilm", "e5small", "bgesmall"]
STRONG_PAIR = ["e5base", "bgebase"]
STRONG_TRIO = ["e5base", "bgebase", "bgelarge"]
PARAMS = {
    "bm25": 0.0, "minilm": 22.7, "e5small": 33.4, "bgesmall": 33.4,
    "e5base": 109.5, "bgebase": 109.5, "bgelarge": 335.1, "qwen3emb": 595.8,
    "ce-minilm": 22.7,
}


def available(ds, model):
    return (CACHE / ds / f"{model}.npy").exists()


def save_pq(name, arr):
    np.save(PQ / f"{name}.npy", np.asarray(arr, dtype=np.float32))


def write_csv(name, rows, fields):
    with open(TAB / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    single_rows = []
    ens_rows = []
    hyb_rows = []
    norm_rows = []
    for ds in DATASETS:
        if not (CACHE / ds).exists():
            continue
        doc_ids, _, qids, _, qrels = load_dataset(ds)
        S = {}
        for m in ["bm25"] + DENSE:
            if available(ds, m):
                S[m] = np.load(CACHE / ds / f"{m}.npy").astype(np.float32)
        if not S:
            continue
        dense = [m for m in DENSE if m in S]
        print(f"== {ds}: {len(qids)}q, {len(doc_ids)}d, models={list(S)}", flush=True)

        for m, sc in S.items():
            r = evaluate_scores(sc, doc_ids, qids, qrels)
            single_rows.append({"dataset": ds, "model": m, "params_m": PARAMS[m],
                                "ndcg@10": round(r["ndcg@10"], 4),
                                "recall@100": round(r["recall@100"], 4),
                                "mrr@10": round(r["mrr@10"], 4), "n_queries": len(qids)})
            save_pq(f"{ds}__single__{m}", r["per_query_ndcg@10"])

        # Dense-dense ensembles with equal weights by default.
        for k in [2, 3]:
            for combo in itertools.combinations(dense, k):
                sc = fused_scores([S[m] for m in combo], [1.0] * k, norm="z")
                r = evaluate_scores(sc, doc_ids, qids, qrels)
                cname = "+".join(combo)
                ens_rows.append({"dataset": ds, "combo": cname, "k": k,
                                 "params_m": round(sum(PARAMS[m] for m in combo), 1),
                                 "norm": "z", "ndcg@10": round(r["ndcg@10"], 4),
                                 "recall@100": round(r["recall@100"], 4),
                                 "mrr@10": round(r["mrr@10"], 4)})
                save_pq(f"{ds}__ens__{cname}", r["per_query_ndcg@10"])
        # Curated five-model and three-model ensembles that must exist on every
        # dataset regardless of whether bge-large was run there.
        curated = [
            ("minilm", "e5small", "bgesmall", "e5base", "bgebase"),
            ("minilm", "bgesmall", "bgebase"),
            ("minilm", "e5base", "bgebase"),
        ]
        existing = {(r["dataset"], r["combo"]) for r in ens_rows}
        for combo in curated:
            cname = "+".join(combo)
            if all(m in S for m in combo) and (ds, cname) not in existing:
                sc = fused_scores([S[m] for m in combo], [1.0] * len(combo), norm="z")
                r = evaluate_scores(sc, doc_ids, qids, qrels)
                ens_rows.append({"dataset": ds, "combo": cname, "k": len(combo),
                                 "params_m": round(sum(PARAMS[m] for m in combo), 1),
                                 "norm": "z", "ndcg@10": round(r["ndcg@10"], 4),
                                 "recall@100": round(r["recall@100"], 4),
                                 "mrr@10": round(r["mrr@10"], 4)})
                save_pq(f"{ds}__ens__{cname}", r["per_query_ndcg@10"])
        # Full ensemble of all available dense models.
        if len(dense) > 3:
            combo = tuple(dense)
            cname = "+".join(combo)
            if (ds, cname) not in {(r["dataset"], r["combo"]) for r in ens_rows}:
                sc = fused_scores([S[m] for m in combo], [1.0] * len(combo), norm="z")
                r = evaluate_scores(sc, doc_ids, qids, qrels)
                ens_rows.append({"dataset": ds, "combo": cname, "k": len(combo),
                                 "params_m": round(sum(PARAMS[m] for m in combo), 1),
                                 "norm": "z", "ndcg@10": round(r["ndcg@10"], 4),
                                 "recall@100": round(r["recall@100"], 4),
                                 "mrr@10": round(r["mrr@10"], 4)})
                save_pq(f"{ds}__ens__{cname}", r["per_query_ndcg@10"])

        # Fusion-operator comparison on the strongest available fixed sets.
        probe_sets = []
        if all(m in S for m in SMALL_TRIO):
            probe_sets.append(("small-trio", SMALL_TRIO))
        if all(m in S for m in STRONG_PAIR):
            probe_sets.append(("strong-pair", STRONG_PAIR))
        if all(m in S for m in STRONG_TRIO):
            probe_sets.append(("strong-trio", STRONG_TRIO))
        for label, combo in probe_sets:
            for norm in ["z", "minmax", "rank", "borda"]:
                sc = fused_scores([S[m] for m in combo], [1.0] * len(combo), norm=norm)
                r = evaluate_scores(sc, doc_ids, qids, qrels)
                norm_rows.append({"dataset": ds, "set": label, "combo": "+".join(combo),
                                  "norm": norm, "ndcg@10": round(r["ndcg@10"], 4),
                                  "recall@100": round(r["recall@100"], 4)})
                save_pq(f"{ds}__norm__{label}__{norm}", r["per_query_ndcg@10"])

        # Hybrid BM25 + dense (single and ensembles), sweep BM25 weight.
        if "bm25" in S:
            targets = [(m, [m]) for m in dense]
            if all(m in S for m in SMALL_TRIO):
                targets.append(("small-trio", SMALL_TRIO))
            if all(m in S for m in STRONG_PAIR):
                targets.append(("strong-pair", STRONG_PAIR))
            if all(m in S for m in STRONG_TRIO):
                targets.append(("strong-trio", STRONG_TRIO))
            for label, combo in targets:
                for wb in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
                    ws = [wb] + [(1 - wb) / len(combo)] * len(combo)
                    sc = fused_scores([S["bm25"]] + [S[m] for m in combo], ws, norm="z")
                    r = evaluate_scores(sc, doc_ids, qids, qrels)
                    hyb_rows.append({"dataset": ds, "target": label, "combo": "+".join(combo),
                                     "w_bm25": wb, "ndcg@10": round(r["ndcg@10"], 4),
                                     "recall@100": round(r["recall@100"], 4)})
                    if wb in (0.1, 0.2, 0.3):
                        save_pq(f"{ds}__hyb__{label}__w{int(wb*100):02d}", r["per_query_ndcg@10"])

    write_csv("singles.csv", single_rows,
              ["dataset", "model", "params_m", "ndcg@10", "recall@100", "mrr@10", "n_queries"])
    write_csv("ensembles.csv", ens_rows,
              ["dataset", "combo", "k", "params_m", "norm", "ndcg@10", "recall@100", "mrr@10"])
    write_csv("norm_ablation.csv", norm_rows,
              ["dataset", "set", "combo", "norm", "ndcg@10", "recall@100"])
    write_csv("hybrids.csv", hyb_rows,
              ["dataset", "target", "combo", "w_bm25", "ndcg@10", "recall@100"])
    print("wrote tables:", len(single_rows), len(ens_rows), len(norm_rows), len(hyb_rows))


if __name__ == "__main__":
    main()
