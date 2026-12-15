"""Pairwise complementarity analysis for dense-dense ensembles.

For every dataset and every pair of available encoders, computes:
- top-10 Jaccard overlap between the two rankings (mean over queries)
- mean per-query nDCG@10 of each member and of equal-weight z-score fusion
- Delta = fusion - max(member1, member2), plus win/tie/loss counts
- accuracy gap between members
Saves results/tables/complementarity.csv.
"""
import csv
import itertools
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beir_utils import DATASETS, load_dataset, ndcg_at_k, topk_from_scores  # noqa: E402
from fusion import fused_scores  # noqa: E402

CACHE = Path(os.environ.get("ARIS_CACHE", r"D:\aris\cache")) / "scores"
TAB = ROOT / "results" / "tables"
DENSE = ["minilm", "e5small", "bgesmall", "e5base", "bgebase", "bgelarge"]


def pq_ndcg(S, doc_ids, qids, qrels):
    top = topk_from_scores(S, 10)
    return np.array([ndcg_at_k([doc_ids[j] for j in top[i]], qrels[qids[i]], 10)
                     for i, q in enumerate(qids)], dtype=np.float32)


def main():
    rows = []
    for ds in DATASETS:
        if not (CACHE / ds).exists():
            continue
        doc_ids, _, qids, _, qrels = load_dataset(ds)
        models = [m for m in DENSE if (CACHE / ds / f"{m}.npy").exists()]
        if len(models) < 2:
            continue
        S = {m: np.load(CACHE / ds / f"{m}.npy").astype(np.float32) for m in models}
        pq = {m: pq_ndcg(S[m], doc_ids, qids, qrels) for m in models}
        top10 = {m: topk_from_scores(S[m], 10) for m in models}
        for m1, m2 in itertools.combinations(models, 2):
            sets1 = [set(row) for row in top10[m1]]
            sets2 = [set(row) for row in top10[m2]]
            jac = np.array([len(a & b) / 10.0 for a, b in zip(sets1, sets2)])
            fused = fused_scores([S[m1], S[m2]], [1.0, 1.0], norm="z")
            pf = pq_ndcg(fused, doc_ids, qids, qrels)
            best_single = max(float(pq[m1].mean()), float(pq[m2].mean()))
            per_query_oracle = np.maximum(pq[m1], pq[m2])
            delta_q = pf - per_query_oracle  # fused vs the better member query-by-query
            rows.append({
                "dataset": ds, "m1": m1, "m2": m2,
                "jaccard10": round(float(jac.mean()), 4),
                "ndcg_m1": round(float(pq[m1].mean()), 4),
                "ndcg_m2": round(float(pq[m2].mean()), 4),
                "ndcg_best_single": round(best_single, 4),
                "ndcg_fused": round(float(pf.mean()), 4),
                "delta_fused_minus_best": round(float(pf.mean()) - best_single, 4),
                "acc_gap": round(abs(float(pq[m1].mean()) - float(pq[m2].mean())), 4),
                "win_frac": round(float((delta_q > 1e-9).mean()), 4),
                "tie_frac": round(float((np.abs(delta_q) <= 1e-9).mean()), 4),
                "loss_frac": round(float((delta_q < -1e-9).mean()), 4),
                "per_query_oracle_ndcg": round(float(per_query_oracle.mean()), 4),
            })
    with open(TAB / "complementarity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # Correlations across dataset-pair cells.
    d = np.array([r["delta_fused_minus_best"] for r in rows])
    j = np.array([r["jaccard10"] for r in rows])
    g = np.array([r["acc_gap"] for r in rows])
    b = np.array([r["ndcg_best_single"] for r in rows])
    print(f"cells={len(rows)}")
    for name, x in [("jaccard10", j), ("acc_gap", g), ("best_member_ndcg", b)]:
        r_p, p_p = stats.pearsonr(x, d)
        r_s, p_s = stats.spearmanr(x, d)
        print(f"  delta vs {name}: pearson {r_p:.3f} (p={p_p:.2g}), spearman {r_s:.3f} (p={p_s:.2g})")
    # Per-dataset means.
    for ds in sorted(set(r["dataset"] for r in rows)):
        sub = [r for r in rows if r["dataset"] == ds]
        print(f"  {ds}: mean delta {np.mean([r['delta_fused_minus_best'] for r in sub]):+.4f}, "
              f"mean J {np.mean([r['jaccard10'] for r in sub]):.3f}, "
              f"win/tie/loss {np.mean([r['win_frac'] for r in sub]):.2f}/"
              f"{np.mean([r['tie_frac'] for r in sub]):.2f}/{np.mean([r['loss_frac'] for r in sub]):.2f}")


if __name__ == "__main__":
    main()
