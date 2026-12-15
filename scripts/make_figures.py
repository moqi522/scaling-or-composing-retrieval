"""Generate the paper figures from results/tables CSVs."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
PQ = ROOT / "results" / "per_query"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

DS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs"]
DS_LABEL = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna",
            "fiqa": "FiQA", "scidocs": "SciDocs"}
COLORS = {"bm25": "#4d4d4d", "minilm": "#7f7f7f", "e5small": "#1b9e77", "bgesmall": "#2c7fb8",
          "e5base": "#d95f02", "bgebase": "#7570b3", "bgelarge": "#e7298a",
          "ens": "#66a61e", "hybrid": "#e6ab02", "rerank": "#a6761d"}
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})

PARAMS = {"bm25": 0.0, "minilm": 22.7, "e5small": 33.4, "bgesmall": 33.4,
          "e5base": 109.5, "bgebase": 109.5, "bgelarge": 335.1, "ce-minilm": 22.7}


def load_tables():
    s = pd.read_csv(TAB / "singles.csv")
    e = pd.read_csv(TAB / "ensembles.csv")
    h = pd.read_csv(TAB / "hybrids.csv")
    n = pd.read_csv(TAB / "norm_ablation.csv")
    c = pd.read_csv(TAB / "complementarity.csv")
    r = pd.read_csv(TAB / "rerank.csv") if (TAB / "rerank.csv").exists() else pd.DataFrame()
    l = pd.read_csv(TAB / "lodo.csv") if (TAB / "lodo.csv").exists() else pd.DataFrame()
    return s, e, h, n, c, r, l


def macro(df, value="ndcg@10"):
    return df.groupby("dataset")[value].mean().reindex(DS)


def macro_ci(files, n_boot=1000, seed=0):
    """Two-level bootstrap 95% CI for the macro mean of per-query arrays."""
    arrs = []
    for f in files:
        p = PQ / (f + ".npy")
        if not p.exists():
            return None
        arrs.append(np.load(p).astype(np.float64))
    rng = np.random.RandomState(seed)
    n_d = len(arrs)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, n_d, n_d)
        means = []
        for j in pick:
            a = arrs[j]
            idx = rng.randint(0, len(a), size=len(a))
            means.append(a[idx].mean())
        boot[b] = np.mean(means)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fig_pareto(s, e, h, r, l):
    pts = []
    FIVE = set(DS)

    # singles (only models evaluated on all five datasets)
    for m, g in s.groupby("model"):
        if set(g["dataset"]) != FIVE:
            continue
        pts.append({"label": m, "params": PARAMS.get(m, g["params_m"].iloc[0]),
                    "ndcg": g["ndcg@10"].mean(), "kind": "single",
                    "files": [f"{ds}__single__{m}" for ds in DS]})
    # selected ensembles
    for combo in ["minilm+e5small+bgesmall", "bgesmall+bgebase", "e5base+bgebase",
                  "bgesmall+e5base+bgebase", "minilm+bgesmall+bgebase",
                  "minilm+e5base+bgebase", "minilm+e5small+bgesmall+e5base+bgebase"]:
        g = e[e["combo"] == combo]
        if len(g) and set(g["dataset"]) == FIVE:
            pts.append({"label": combo, "params": g["params_m"].iloc[0],
                        "ndcg": g["ndcg@10"].mean(), "kind": "ens",
                        "files": [f"{ds}__ens__{combo}" for ds in DS]})
    # hybrids at w=0.1 (equal weights across datasets)
    for target, lab, p in [("bgebase", "BGE-base+BM25", 109.5),
                           ("strong-pair", "E5-b+BGE-b+BM25", 219.0),
                           ("small-trio", "small-trio+BM25", 89.5)]:
        g = h[(h["target"] == target) & (np.isclose(h["w_bm25"], 0.1))]
        if len(g) == 5:
            pts.append({"label": lab, "params": p, "ndcg": g["ndcg@10"].mean(), "kind": "hybrid",
                        "files": [f"{ds}__hyb__{target}__w10" for ds in DS]})
    # LODO-weighted hybrid point (the best five-dataset configuration)
    if len(l):
        sub = l[l["config"] == "bm25+pair"]
        if len(sub) == 5:
            pts.append({"label": "E5-b+BGE-b+BM25 (LODO)", "params": 219.0,
                        "ndcg": sub["lodo_ndcg@10"].mean(), "kind": "hybrid",
                        "files": [f"{ds}__lodo__bm25+pair" for ds in DS]})
    # rerank points (only when evaluated on all five datasets)
    if len(r):
        for (base, rer), sub in r.groupby(["base", "reranker"]):
            for k in sorted(sub["k"].unique()):
                gg = sub[sub["k"] == k]
                if set(gg["dataset"]) != FIVE:
                    continue
                p = sum(PARAMS.get(x, 0) for x in base.split("+")) + (22.7 if rer == "ce-minilm" else 278.0)
                lab = base + ("+CE" if rer == "ce-minilm" else "+BGE-rer")
                pts.append({"label": lab, "params": p, "ndcg": gg["ndcg@10"].mean(), "kind": "rerank",
                            "files": [f"{ds}__rerank__{base}__{rer}__k{k}" for ds in DS]})
    df = pd.DataFrame(pts)
    cis = []
    for files in df["files"]:
        ci = macro_ci(files)
        cis.append(ci if ci else (np.nan, np.nan))
    df["ci_lo"] = [c[0] for c in cis]
    df["ci_hi"] = [c[1] for c in cis]
    # Pareto frontier on macro mean (at equal parameter count, keep the best first)
    df = df.sort_values(["params", "ndcg"], ascending=[True, False]).reset_index(drop=True)
    pareto = []
    best = -1.0
    for i, row in df.iterrows():
        if row["ndcg"] > best + 1e-12:
            pareto.append(row)
            best = row["ndcg"]
    par = pd.DataFrame(pareto)
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    style = {"single": ("o", COLORS["minilm"]), "ens": ("s", COLORS["ens"]),
             "hybrid": ("^", COLORS["hybrid"]), "rerank": ("D", COLORS["rerank"])}
    for kind, (mk, col) in style.items():
        sub = df[df["kind"] == kind].copy()
        if len(sub):
            lo = sub["ci_lo"].fillna(sub["ndcg"])
            hi = sub["ci_hi"].fillna(sub["ndcg"])
            yerr = np.vstack([sub["ndcg"] - lo, hi - sub["ndcg"]])
            ax.errorbar(sub["params"], sub["ndcg"], yerr=yerr, fmt=mk, color=col,
                        ms=5, capsize=2, elinewidth=0.8, label=kind, zorder=3)
    ax.plot(par["params"], par["ndcg"], color="black", lw=1.2, ls="--", zorder=2, label="Pareto frontier")
    for _, row in df.iterrows():
        if row["label"] in ["bm25", "minilm", "e5small", "bgesmall", "e5base", "bgebase",
                            "e5base+bgebase", "BGE-base+BM25", "E5-b+BGE-b+BM25",
                            "E5-b+BGE-b+BM25 (LODO)",
                            "small-trio+BM25", "bgebase+CE", "e5base+bgebase+CE"]:
            ax.annotate(row["label"], (row["params"], row["ndcg"]), fontsize=6.5,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Total neural parameters (M)")
    ax.set_ylabel("Mean nDCG@10 (5 BEIR datasets)")
    ax.set_xscale("symlog", linthresh=20)
    ax.set_xticks([0, 22.7, 33.4, 109.5, 335.1])
    ax.set_xticklabels(["0", "22.7", "33.4", "109.5", "335.1"])
    ax.legend(loc="lower right", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "pareto.pdf", bbox_inches="tight")
    plt.close(fig)
    df.to_csv(TAB / "pareto_points.csv", index=False)
    par.to_csv(TAB / "pareto_frontier.csv", index=False)
    return df, par


def fig_complementarity(c):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axes[0]
    for ds, g in c.groupby("dataset"):
        ax.scatter(g["acc_gap"], g["delta_fused_minus_best"], s=22, alpha=0.8, label=DS_LABEL[ds])
    r_p = stats.pearsonr(c["acc_gap"], c["delta_fused_minus_best"])
    b, a = np.polyfit(c["acc_gap"], c["delta_fused_minus_best"], 1)
    xs = np.linspace(0, c["acc_gap"].max(), 50)
    ax.plot(xs, a + b * xs, color="black", lw=1, ls="--")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Accuracy gap between members (nDCG@10)")
    ax.set_ylabel("Fusion − best single (nDCG@10)")
    ax.set_title(f"(a) Strength gap  (r={r_p[0]:.2f})")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    ax = axes[1]
    close = c[c["acc_gap"] < 0.03]
    for ds, g in close.groupby("dataset"):
        ax.scatter(g["jaccard10"], g["delta_fused_minus_best"], s=26, alpha=0.85, label=DS_LABEL[ds])
    if len(close) > 2:
        r_p2 = stats.pearsonr(close["jaccard10"], close["delta_fused_minus_best"])
        b2, a2 = np.polyfit(close["jaccard10"], close["delta_fused_minus_best"], 1)
        xs = np.linspace(close["jaccard10"].min(), close["jaccard10"].max(), 50)
        ax.plot(xs, a2 + b2 * xs, color="black", lw=1, ls="--")
        ax.set_title(f"(b) Disagreement, close pairs (r={r_p2[0]:.2f})")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Top-10 Jaccard overlap")
    ax.set_ylabel("Fusion − best single (nDCG@10)")
    fig.tight_layout()
    fig.savefig(FIG / "complementarity.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_norm(n):
    order = ["z", "minmax", "rank", "borda"]
    labels = ["z-score", "min-max", "RRF", "Borda"]
    g = n.groupby("norm")["ndcg@10"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.bar(range(4), g.values, color=["#2c7fb8", "#7fcdbb", "#fdae6b", "#e6550d"])
    for i, v in enumerate(g.values):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(g.min() - 0.01, g.max() + 0.01)
    ax.set_ylabel("Mean nDCG@10")
    fig.tight_layout()
    fig.savefig(FIG / "norm_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_hybrid(h):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for target, col, mk in [("bgebase", "#2c7fb8", "o"), ("e5base+bgebase", "#7570b3", "s"),
                            ("small-trio", "#66a61e", "^")]:
        g = h[h["target"] == target].groupby("w_bm25")["ndcg@10"].mean()
        if len(g):
            ax.plot(g.index, g.values, marker=mk, ms=4, color=col, label=target)
    ax.set_xlabel("BM25 weight $w_{BM25}$")
    ax.set_ylabel("Mean nDCG@10")
    ax.legend(frameon=False)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    fig.tight_layout()
    fig.savefig(FIG / "hybrid_weight.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_rerank(r):
    if not len(r):
        return
    g = r[r["k"].isin([10, 25, 50, 100])]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for base, col, mk in [("bgebase", "#7570b3", "o"), ("e5base+bgebase", "#e7298a", "s")]:
        sub = g[g["base"] == base]
        if len(sub):
            s = sub.groupby("k")["ndcg@10"].mean()
            ax.plot(s.index, s.values, marker=mk, color=col, label=base)
    ax.set_xlabel("Rerank depth $k$")
    ax.set_ylabel("Mean nDCG@10")
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "rerank_depth.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_winloss(c):
    g = c.groupby("dataset")[["win_frac", "tie_frac", "loss_frac"]].mean().reindex(DS)
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    bottom = np.zeros(len(g))
    for col, lab, color in [("win_frac", "fused beats both", "#1b9e77"),
                            ("tie_frac", "ties better member", "#bdbdbd"),
                            ("loss_frac", "below better member", "#d95f02")]:
        ax.bar(range(len(g)), g[col].values, bottom=bottom, label=lab, color=color)
        bottom += g[col].values
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([DS_LABEL[d] for d in g.index], rotation=20, ha="right")
    ax.set_ylabel("Fraction of queries")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "winloss.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    s, e, h, n, c, r, l = load_tables()
    df, par = fig_pareto(s, e, h, r, l)
    print("Pareto frontier:")
    print(par[["label", "params", "ndcg", "kind"]].to_string(index=False))
    fig_complementarity(c)
    fig_norm(n)
    fig_hybrid(h)
    fig_rerank(r)
    fig_winloss(c)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
