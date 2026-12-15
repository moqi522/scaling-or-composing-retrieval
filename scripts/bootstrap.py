"""Paired bootstrap tests for the main comparisons.

Reads per-query nDCG@10 arrays saved by analyze.py / lodo.py / run_rerank.py
from results/per_query and writes results/tables/bootstrap.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beir_utils import paired_bootstrap  # noqa: E402

PQ = ROOT / "results" / "per_query"
TAB = ROOT / "results" / "tables"
DATASETS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs"]

# (comparison label, A filename template, B filename template)
COMPS = [
    ("bgebase vs bm25", "{ds}__single__bgebase", "{ds}__single__bm25"),
    ("bgebase vs minilm", "{ds}__single__bgebase", "{ds}__single__minilm"),
    ("bgebase vs bgelarge", "{ds}__single__bgebase", "{ds}__single__bgelarge"),
    ("bgebase vs small-trio", "{ds}__single__bgebase", "{ds}__ens__minilm+e5small+bgesmall"),
    ("bgebase vs strong-pair", "{ds}__single__bgebase", "{ds}__ens__e5base+bgebase"),
    ("bgebase vs bge-s+bge-b", "{ds}__single__bgebase", "{ds}__ens__bgesmall+bgebase"),
    ("bgebase vs minilm+bge-s+bge-b", "{ds}__single__bgebase", "{ds}__ens__minilm+bgesmall+bgebase"),
    ("bgebase vs bm25+bgebase w0.1", "{ds}__single__bgebase", "{ds}__hyb__bgebase__w10"),
    ("strong-pair vs bm25+pair w0.1", "{ds}__ens__e5base+bgebase", "{ds}__hyb__strong-pair__w10"),
    ("bgebase vs bm25+bgebase LODO", "{ds}__single__bgebase", "{ds}__lodo__bm25+bgebase"),
    ("bgebase vs bm25+pair LODO", "{ds}__single__bgebase", "{ds}__lodo__bm25+pair"),
    ("pair equal vs pair LODO", "{ds}__ens__e5base+bgebase", "{ds}__lodo__pair"),
    ("pair equal vs pair oracle", "{ds}__ens__e5base+bgebase", "{ds}__oracle__pair"),
    ("bgebase vs CE-rerank(bgebase,k50)", "{ds}__single__bgebase", "{ds}__rerank__bgebase__ce-minilm__k50"),
    ("pair vs CE-rerank(pair,k50)", "{ds}__ens__e5base+bgebase", "{ds}__rerank__e5base+bgebase__ce-minilm__k50"),
    ("bm25 vs CE-rerank(bm25,k50)", "{ds}__single__bm25", "{ds}__rerank__bm25__ce-minilm__k50"),
    ("bgebase vs BGE-rerank(bgebase,k50)", "{ds}__single__bgebase", "{ds}__rerank__bgebase__bge-reranker-base__k50"),
    ("bgebase vs BGE-rerank(bgebase,k20)", "{ds}__single__bgebase", "{ds}__rerank__bgebase__bge-reranker-base__k20"),
    ("pair z vs RRF", "{ds}__norm__strong-pair__z", "{ds}__norm__strong-pair__rank"),
    ("pair z vs minmax", "{ds}__norm__strong-pair__z", "{ds}__norm__strong-pair__minmax"),
    ("pair z vs Borda", "{ds}__norm__strong-pair__z", "{ds}__norm__strong-pair__borda"),
    ("trio z vs RRF", "{ds}__norm__small-trio__z", "{ds}__norm__small-trio__rank"),
]


def macro_bootstrap(diffs_by_ds, n_boot=5000, seed=0):
    """Two-level bootstrap over datasets and queries for the macro-average delta."""
    rng = np.random.RandomState(seed)
    ds = list(diffs_by_ds)
    arrs = [np.asarray(diffs_by_ds[d], dtype=np.float64) for d in ds]
    n_d = len(arrs)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, n_d, size=n_d)
        means = []
        for j in pick:
            a = arrs[j]
            idx = rng.randint(0, len(a), size=len(a))
            means.append(a[idx].mean())
        boot[b] = np.mean(means)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi), float(boot.std())


def main():
    rows = []
    for label, fa, fb in COMPS:
        ds_deltas = []
        diffs = {}
        per_ds = []
        for ds in DATASETS:
            pa = PQ / (fa.format(ds=ds) + ".npy")
            pb = PQ / (fb.format(ds=ds) + ".npy")
            if not (pa.exists() and pb.exists()):
                continue
            a = np.load(pa)
            b = np.load(pb)
            if len(a) != len(b):
                print("length mismatch", label, ds, len(a), len(b)); continue
            delta, lo, hi, p = paired_bootstrap(a, b, n_boot=10000, seed=0)
            ds_deltas.append(delta)
            diffs[ds] = a - b
            per_ds.append((ds, delta, lo, hi, p, len(a), int((a > b).sum()),
                           int((b > a).sum()), int((a == b).sum())))
            rows.append({"comparison": label, "dataset": ds, "delta": round(delta, 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4), "p": round(p, 5),
                         "n_queries": len(a),
                         "a_wins": int((a > b).sum()), "b_wins": int((b > a).sum())})
        if ds_deltas:
            mlo, mhi, msd = macro_bootstrap(diffs)
            n_sig = sum(1 for x in per_ds if x[4] < 0.05 and x[1] > 0)
            n_sig_neg = sum(1 for x in per_ds if x[4] < 0.05 and x[1] < 0)
            rows.append({"comparison": label, "dataset": "MACRO_AVG",
                         "delta": round(float(np.mean(ds_deltas)), 4),
                         "ci_low": round(mlo, 4), "ci_high": round(mhi, 4), "p": "",
                         "n_queries": len(ds_deltas),
                         "a_wins": int(sum(1 for d in ds_deltas if d > 0)),
                         "b_wins": int(sum(1 for d in ds_deltas if d < 0)),
                         "n_sig_pos": n_sig, "n_sig_neg": n_sig_neg})
    fields = ["comparison", "dataset", "delta", "ci_low", "ci_high", "p", "n_queries",
              "a_wins", "b_wins", "n_sig_pos", "n_sig_neg"]
    with open(TAB / "bootstrap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print("wrote", len(rows), "bootstrap rows")
    for r in rows:
        if r["dataset"] == "MACRO_AVG":
            print(f"  {r['comparison']:34s} avg {r['delta']:+.4f} CI[{r['ci_low']:+.4f},{r['ci_high']:+.4f}] "
                  f"A>B in {r['a_wins']}/{r['n_queries']} (sig+ {r.get('n_sig_pos')}, sig- {r.get('n_sig_neg')})")


if __name__ == "__main__":
    main()
