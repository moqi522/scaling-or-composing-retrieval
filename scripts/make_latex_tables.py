"""Generate LaTeX table fragments from result CSVs (so every number is traceable).

Writes to paper/tables/*.tex; the paper \\input's these files.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

DS = ["scifact", "nfcorpus", "arguana", "fiqa", "scidocs"]
DS_HEAD = ["SciFact", "NFCorpus", "ArguAna", "FiQA", "SciDocs"]
DS_LABEL = dict(zip(DS, DS_HEAD))
PARAMS = {"bm25": 0.0, "minilm": 22.7, "e5small": 33.4, "bgesmall": 33.4,
          "e5base": 109.5, "bgebase": 109.5, "bgelarge": 335.1}


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:.{nd}f}"


def main():
    s = pd.read_csv(TAB / "singles.csv")
    e = pd.read_csv(TAB / "ensembles.csv")
    h = pd.read_csv(TAB / "hybrids.csv")
    l = pd.read_csv(TAB / "lodo.csv")
    n = pd.read_csv(TAB / "norm_ablation.csv")
    r = pd.read_csv(TAB / "rerank.csv") if (TAB / "rerank.csv").exists() else pd.DataFrame()

    # ---------- main table ----------
    def single_vals(model):
        sub = s[s["model"] == model]
        d = {ds: sub[sub["dataset"] == ds]["ndcg@10"].iloc[0] for ds in DS if (sub["dataset"] == ds).any()}
        return d, float(np.mean(list(d.values())))

    def ens_vals(combo):
        sub = e[e["combo"] == combo]
        d = {ds: sub[sub["dataset"] == ds]["ndcg@10"].iloc[0] for ds in DS if (sub["dataset"] == ds).any()}
        return d, float(np.mean(list(d.values())))

    def hyb_vals(target, w=0.1):
        sub = h[(h["target"] == target) & (np.isclose(h["w_bm25"], w))]
        d = {ds: sub[sub["dataset"] == ds]["ndcg@10"].iloc[0] for ds in DS if (sub["dataset"] == ds).any()}
        return d, float(np.mean(list(d.values())))

    def lodo_vals(config):
        sub = l[l["config"] == config]
        d = {ds: sub[sub["target"] == ds]["lodo_ndcg@10"].iloc[0] for ds in DS if (sub["target"] == ds).any()}
        return d, float(np.mean(list(d.values())))

    def rerank_vals(base, reranker, k):
        sub = r[(r["base"] == base) & (r["reranker"] == reranker) & (r["k"] == k)]
        d = {ds: sub[sub["dataset"] == ds]["ndcg@10"].iloc[0] for ds in DS if (sub["dataset"] == ds).any()}
        return d, float(np.mean(list(d.values())))

    rows = []
    rows.append(("BM25", 0.0, *single_vals("bm25")))
    for m, name, p in [("minilm", "MiniLM-L6-v2", 22.7), ("e5small", "E5-small-v2", 33.4),
                       ("bgesmall", "BGE-small-en-v1.5", 33.4), ("e5base", "E5-base-v2", 109.5),
                       ("bgebase", "BGE-base-en-v1.5", 109.5), ("bgelarge", "BGE-large-en-v1.5", 335.1)]:
        dv, avg = single_vals(m)
        if len(dv) >= 3:
            rows.append((name, p, dv, avg))
    rows.append(("\\quad Dense ens.: MiniLM+E5-s+BGE-s", 89.5, *ens_vals("minilm+e5small+bgesmall")))
    rows.append(("\\quad Dense ens.: BGE-s+BGE-b", 142.9, *ens_vals("bgesmall+bgebase")))
    rows.append(("\\quad Dense ens.: MiniLM+BGE-s+BGE-b", 165.6, *ens_vals("minilm+bgesmall+bgebase")))
    rows.append(("\\quad Dense ens.: E5-b+BGE-b", 219.0, *ens_vals("e5base+bgebase")))
    rows.append(("\\quad Dense ens.: MiniLM+E5-b+BGE-b", 241.7, *ens_vals("minilm+e5base+bgebase")))
    rows.append(("\\quad Dense ens.: all five", 308.5, *ens_vals("minilm+e5small+bgesmall+e5base+bgebase")))
    rows.append(("\\quad BM25 + BGE-base ($w{=}0.1$)", 109.5, *hyb_vals("bgebase", 0.1)))
    rows.append(("\\quad BM25 + small trio ($w{=}0.1$)", 89.5, *hyb_vals("small-trio", 0.1)))
    rows.append(("\\quad BM25 + E5-b+BGE-b (LODO)", 219.0, *lodo_vals("bm25+pair")))
    if len(r):
        dv, avg = rerank_vals("bgebase", "ce-minilm", 50)
        if len(dv) >= 3:
            rows.append(("\\quad BGE-base + CE-MiniLM (top-50)", 132.2, dv, avg))
        # pick best available BGE reranker configuration
        br = r[r["reranker"] == "bge-reranker-base"]
        if len(br):
            for k in sorted(br["k"].unique()):
                dv, avg = rerank_vals("bgebase", "bge-reranker-base", k)
                if len(dv) >= 3:
                    rows.append((f"\\quad BGE-base + BGE-reranker (top-{k})", 387.5, dv, avg))

    lines = []
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Main results: nDCG@10 on the five BEIR test sets and macro average. "
                 "Params is the total number of neural parameters (M) invoked by the pipeline; BM25 has none. "
                 "Dense ensembles use equal-weight per-query z-score fusion; BM25 hybrids use a fixed "
                 "$w_{BM25}=0.1$ unless marked LODO (weight selected on the other four datasets). "
                 "CE = cross-encoder reranker. $^\\dagger$Rows evaluated on fewer than five collections report "
                 "the average over their available entries only and are not comparable to five-dataset averages; "
                 "specifically, BGE-large was run on SciFact, NFCorpus and ArguAna (encoding FiQA/SciDocs at "
                 "335M exceeded our compute budget); for comparison, BGE-base averages 0.524 on those same "
                 "three datasets. Best five-dataset result per column is in bold.}")
    lines.append("\\label{tab:main}")
    lines.append("\\small")
    lines.append("\\setlength{\\tabcolsep}{4.2pt}")
    lines.append("\\begin{tabular}{@{}l r c c c c c c@{}}")
    lines.append("\\toprule")
    lines.append("Method & Params & " + " & ".join(DS_HEAD) + " & Avg. \\\\")
    lines.append("\\midrule")
    # compute best per column among rows with 5 datasets
    five = [rw for rw in rows if len(rw[2]) == 5]
    best = {ds: max(rw[2][ds] for rw in five) for ds in DS}
    best_avg = max(rw[3] for rw in five)
    for name, p, dv, avg in rows:
        cells = []
        for ds in DS:
            v = dv.get(ds)
            if v is None:
                cells.append("--")
            else:
                txt = fmt(v)
                if len(dv) == 5 and abs(v - best[ds]) < 1e-9:
                    txt = "\\textbf{" + txt + "}"
                cells.append(txt)
        avg_txt = fmt(avg)
        if len(dv) == 5 and abs(avg - best_avg) < 1e-9:
            avg_txt = "\\textbf{" + avg_txt + "}"
        if len(dv) < 5:
            avg_txt = avg_txt + "$^\\dagger$"
        p_txt = "0" if p == 0 else f"{p:.1f}"
        lines.append(f"{name} & {p_txt} & " + " & ".join(cells) + f" & {avg_txt} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    (OUT / "main.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- normalizer ablation ----------
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Macro-average nDCG@10 of two dense ensembles under four per-query normalisers.}",
             "\\label{tab:norm}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}l cccc@{}}", "\\toprule",
             "Ensemble & z-score & min--max & RRF & Borda \\\\", "\\midrule"]
    for label, set_name in [("small-trio", "small-trio"), ("strong-pair", "strong-pair")]:
        vals = []
        for nm in ["z", "minmax", "rank", "borda"]:
            vals.append(n[(n["set"] == set_name) & (n["norm"] == nm)]["ndcg@10"].mean())
        lines.append(f"{label} & " + " & ".join(fmt(v, 4) for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "norm.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- LODO ablation ----------
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Weight selection: macro-average nDCG@10. Equal = equal weight over all components; "
             "Fixed = $w_{BM25}{=}0.1$ (hybrids) or equal (dense); LODO = weight tuned on the other four "
             "datasets; Oracle = weight tuned on the target test set (upper bound).}",
             "\\label{tab:lodo}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{@{}l cccc@{}}", "\\toprule",
             "Configuration & Equal & Fixed & LODO & Oracle \\\\", "\\midrule"]
    for cfg, name in [("pair", "Dense pair"), ("trio", "Dense trio"),
                      ("bm25+bgebase", "BM25+BGE-base"), ("bm25+pair", "BM25+dense pair")]:
        sub = l[l["config"] == cfg]
        vals = [sub["equal_ndcg@10"].mean(), sub["fixed01_ndcg@10"].mean(),
                sub["lodo_ndcg@10"].mean(), sub["oracle_ndcg@10"].mean()]
        lines.append(f"{name} & " + " & ".join(fmt(v) for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "lodo.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- complementarity summary ----------
    c = pd.read_csv(TAB / "complementarity.csv")
    c["close"] = c["acc_gap"] < 0.03
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Dense-pair fusion gain vs.~member strength gap ({len(c)} dataset--pair cells). "
             "$\\Delta$ is fusion minus the better single member (macro nDCG@10). W/T/L compares fused "
             "per-query nDCG@10 with the better member on each query (per-query oracle).}",
             "\\label{tab:comp}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.2pt}",
             "\\begin{tabular}{@{}l r r r ccc@{}}", "\\toprule",
             "Pairs & Cells & Mean $\\Delta$ & Pos.\\ cells & W & T & L \\\\", "\\midrule"]
    for lab, g in [("Gap $<3$ pts", c[c["close"]]), ("Gap $\\ge 3$ pts", c[~c["close"]])]:
        lines.append(f"{lab} & {len(g)} & {g['delta_fused_minus_best'].mean():+.3f} & "
                     f"{int((g['delta_fused_minus_best'] > 0).sum())}/{len(g)} & "
                     f"{g['win_frac'].mean():.2f} & {g['tie_frac'].mean():.2f} & {g['loss_frac'].mean():.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "ens_complementarity.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- rerank control table ----------
    if len(r):
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{Cross-encoder reranking on weak vs.\\ strong first stages (nDCG@10; top-50). "
                 "`+CE' = CE-MiniLM reranker; Pair = E5-base+BGE-base dense ensemble. The same small reranker "
                 "helps BM25 on every dataset but hurts the dense first stages.}",
                 "\\label{tab:rerankcontrol}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.6pt}",
                 "\\begin{tabular}{@{}l cccccc@{}}", "\\toprule",
                 "Dataset & BM25 & +CE & BGE-base & +CE & Pair & +CE \\\\", "\\midrule"]

        def get_rerank(ds, base, reranker, k):
            sub = r[(r["dataset"] == ds) & (r["base"] == base) & (r["reranker"] == reranker) & (r["k"] == k)]
            return sub["ndcg@10"].iloc[0] if len(sub) else np.nan

        for ds in DS:
            bm = s[(s["dataset"] == ds) & (s["model"] == "bm25")]["ndcg@10"]
            bb = s[(s["dataset"] == ds) & (s["model"] == "bgebase")]["ndcg@10"]
            pp = e[(e["dataset"] == ds) & (e["combo"] == "e5base+bgebase")]["ndcg@10"]
            if not len(bm) or not len(bb) or not len(pp):
                continue
            vals = [get_rerank(ds, "bm25", "ce-minilm", 50), get_rerank(ds, "bgebase", "ce-minilm", 50),
                    get_rerank(ds, "e5base+bgebase", "ce-minilm", 50)]
            if all(np.isnan(v) for v in vals):
                continue
            lines.append(f"{DS_LABEL[ds]} & {bm.iloc[0]:.3f} & {fmt(vals[0])} & {bb.iloc[0]:.3f} & "
                         f"{fmt(vals[1])} & {pp.iloc[0]:.3f} & {fmt(vals[2])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "rerank_control.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- rerank depth ----------
    if len(r):
        lines = ["\\begin{table}[t]", "\\centering",
                 "\\caption{CE-MiniLM reranking depth (nDCG@10) on two datasets; base is BGE-base without reranking.}",
                 "\\label{tab:rerankdepth}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
                 "\\begin{tabular}{@{}l ccccc@{}}", "\\toprule",
                 "Dataset & Base & $k{=}10$ & $k{=}25$ & $k{=}50$ & $k{=}100$ \\\\", "\\midrule"]
        for ds in ["scifact", "nfcorpus"]:
            base_val = s[(s["dataset"] == ds) & (s["model"] == "bgebase")]["ndcg@10"]
            base_val = float(base_val.iloc[0]) if len(base_val) else np.nan
            vals = []
            for k in [10, 25, 50, 100]:
                sub = r[(r["dataset"] == ds) & (r["base"] == "bgebase") & (r["reranker"] == "ce-minilm") & (r["k"] == k)]
                vals.append(sub["ndcg@10"].iloc[0] if len(sub) else np.nan)
            lines.append(f"{DS_LABEL[ds]} & {fmt(base_val)} & " + " & ".join(fmt(v) for v in vals) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "rerank_depth.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- hybrid weight sweep ----------
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Macro-average nDCG@10 of sparse--dense hybrids as a function of the BM25 weight.}",
             "\\label{tab:hybridweight}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}l ccccc@{}}", "\\toprule",
             "Dense component & $w{=}0$ & $w{=}0.1$ & $w{=}0.2$ & $w{=}0.3$ & $w{=}0.5$ \\\\", "\\midrule"]
    for target, name in [("bgebase", "BGE-base"),
                         ("small-trio", "small trio"), ("strong-pair", "strong pair")]:
        vals = []
        for w in [0.0, 0.1, 0.2, 0.3, 0.5]:
            sub = h[(h["target"] == target) & (np.isclose(h["w_bm25"], w))]
            vals.append(sub["ndcg@10"].mean() if len(sub) else np.nan)
        lines.append(f"{name} & " + " & ".join(fmt(v) for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "hybrid_weight.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- costs ----------
    c = pd.read_csv(TAB / "costs.csv")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Measured encoding cost on one RTX 3050 Laptop GPU (4GB): mean seconds per 1k documents and "
             "milliseconds per query over the datasets on which the model was run. BM25's query time is for our "
             "unoptimised pure-Python implementation and is not comparable to the GPU encoders.}",
             "\\label{tab:costs}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}l r r r@{}}", "\\toprule",
             "Model & Params (M) & s / 1k docs & ms / query \\\\", "\\midrule"]
    bm25c = c[c["model"] == "bm25"]
    if len(bm25c):
        q = bm25c["ms_per_query"].astype(float).mean()
        lines.append(f"BM25 (Python) & 0 & -- & {q:.1f} \\\\")
    for m in ["minilm", "e5small", "bgesmall", "e5base", "bgebase", "bgelarge"]:
        sub = c[c["model"] == m]
        if len(sub) == 0:
            continue
        sp = sub["sec_per_1k_docs"].astype(float).mean()
        q = sub["ms_per_query"].astype(float).mean()
        lines.append(f"{m} & {sub['params_m'].iloc[0]:.1f} & {sp:.2f} & {q:.1f} \\\\")
    if len(r):
        sub = r[(r["reranker"] == "ce-minilm") & (r["k"] == 50)]
        sec_per_1k = 1000 * sub["time_s"] / sub["n_pairs"]
        lines.append(f"CE-MiniLM (top-50) & 22.7 & \\multicolumn{{2}}{{c}}{{{sec_per_1k.mean():.2f} s / 1k pairs}} \\\\")
        sub2 = r[(r["reranker"] == "bge-reranker-base") & (r["k"] == 20)]
        if len(sub2):
            sp2 = 1000 * sub2["time_s"] / sub2["n_pairs"]
            lines.append(f"BGE-reranker (top-20) & 278.0 & \\multicolumn{{2}}{{c}}{{{sp2.mean():.2f} s / 1k pairs}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "costs.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- supplementary: Recall@100 for main methods ----------
    def get_recall(ds, model=None, combo=None, base=None, rr=None, k=None):
        if model:
            sub = s[(s["dataset"] == ds) & (s["model"] == model)]
            return sub["recall@100"].iloc[0] if len(sub) else np.nan
        if combo:
            sub = e[(e["dataset"] == ds) & (e["combo"] == combo)]
            return sub["recall@100"].iloc[0] if len(sub) else np.nan
        if base:
            sub = r[(r["dataset"] == ds) & (r["base"] == base) & (r["reranker"] == rr) & (r["k"] == k)]
            return sub["recall@100"].iloc[0] if len(sub) else np.nan
        return np.nan

    lines = ["\\begin{table}[h]", "\\centering",
             "\\caption{Recall@100 on the five BEIR test sets and macro average for the main systems.}",
             "\\label{tab:supprecall}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.4pt}",
             "\\begin{tabular}{@{}l ccccc c@{}}", "\\toprule",
             "System & SciFact & NFC & ArguAna & FiQA & SciDocs & Avg \\\\", "\\midrule"]
    recall_rows = [
        ("BM25", ("model", "bm25")),
        ("MiniLM", ("model", "minilm")),
        ("BGE-small", ("model", "bgesmall")),
        ("BGE-base", ("model", "bgebase")),
        ("Small trio (ens.)", ("combo", "minilm+e5small+bgesmall")),
        ("E5-b+BGE-b (ens.)", ("combo", "e5base+bgebase")),
        ("All five (ens.)", ("combo", "minilm+e5small+bgesmall+e5base+bgebase")),
        ("BM25+BGE-base", ("hyb", "bgebase")),
        ("BGE-base+CE (top-50)", ("rk", ("bgebase", "ce-minilm", 50))),
    ]
    for name, key in recall_rows:
        vals = []
        for ds in DS:
            if key[0] == "model":
                v = get_recall(ds, model=key[1])
            elif key[0] == "combo":
                v = get_recall(ds, combo=key[1])
            elif key[0] == "hyb":
                sub = h[(h["dataset"] == ds) & (h["target"] == key[1]) & (np.isclose(h["w_bm25"], 0.1))]
                v = sub["recall@100"].iloc[0] if len(sub) else np.nan
            elif key[0] == "lodo":
                sub = l[(l["target"] == ds) & (l["config"] == key[1])]
                # recall not in lodo.csv: recompute not available; skip
                v = np.nan
            else:
                v = get_recall(ds, base=key[1][0], rr=key[1][1], k=key[1][2])
            vals.append(v)
        if all(np.isnan(v) for v in vals):
            continue
        avg = np.nanmean(vals)
        lines.append(f"{name} & " + " & ".join(fmt(v, 2) for v in vals) + f" & {fmt(avg, 2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "supp_recall.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- supplementary: all dense pairs (5-dataset models) ----------
    core = ["minilm", "e5small", "bgesmall", "e5base", "bgebase"]
    import itertools
    pair_rows = []
    for a, b in itertools.combinations(core, 2):
        combo = f"{a}+{b}"
        sub = e[e["combo"] == combo]
        if set(sub["dataset"]) != set(DS):
            continue
        row = {ds: sub[sub["dataset"] == ds]["ndcg@10"].iloc[0] for ds in DS}
        pair_rows.append((combo, row, float(np.mean(list(row.values()))),
                          PARAMS[a] + PARAMS[b]))
    pair_rows.sort(key=lambda x: -x[2])
    lines = ["\\begin{table}[h]", "\\centering",
             "\\caption{All ten pairs among the five bi-encoders evaluated on every dataset (equal-weight z-score fusion, nDCG@10).}",
             "\\label{tab:supppairs}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.2pt}",
             "\\begin{tabular}{@{}l r ccccc c@{}}", "\\toprule",
             "Pair & Params & SciFact & NFC & ArguAna & FiQA & SciDocs & Avg \\\\", "\\midrule"]
    for combo, row, avg, p in pair_rows:
        lines.append(f"{combo} & {p:.1f} & " + " & ".join(fmt(row[ds]) for ds in DS) + f" & {fmt(avg)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "supp_pairs.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- supplementary: bootstrap summary ----------
    bpath = TAB / "bootstrap.csv"
    if bpath.exists():
        b = pd.read_csv(bpath)
        bm = b[b["dataset"] == "MACRO_AVG"].copy()
        lines = ["\\begin{table}[h]", "\\centering",
                 "\\caption{Paired bootstrap summary (10k resamples per dataset; macro difference with two-level 95\\% CI; "
                 "`Pos. sig.' counts datasets where the difference is significant at $p<0.05$ in the stated direction).}",
                 "\\label{tab:suppboot}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.8pt}",
                 "\\begin{tabular}{@{}l r c c c@{}}", "\\toprule",
                 "Comparison (A vs.\\ B) & A$-$B & 95\\% CI & A$>$B & sig. \\\\", "\\midrule"]
        for _, row in bm.iterrows():
            sig = f"{int(row.get('n_sig_pos', 0))}+ / {int(row.get('n_sig_neg', 0))}$-$"
            lines.append(f"{row['comparison']} & {row['delta']:+.3f} & "
                         f"[{float(row['ci_low']):+.3f}, {float(row['ci_high']):+.3f}] & "
                         f"{int(row['a_wins'])}/{int(row['n_queries'])} & {sig} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "supp_bootstrap.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---------- supplementary: larger reranker table ----------
    if len(r):
        br = r[r["reranker"] == "bge-reranker-base"]
        has50 = len(br[br["k"] == 50]) > 0
        cols = ["Dataset", "BGE-base", "CE-MiniLM (k50)", "BGE-rer (k20)"]
        if has50:
            cols.append("BGE-rer (k50)")
        lines = ["\\begin{table}[h]", "\\centering",
                 "\\caption{BGE-base reranked by a 22.7M MS MARCO cross-encoder and by a 278M BGE reranker (nDCG@10).}",
                 "\\label{tab:supprerank}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
                 "\\begin{tabular}{@{}l " + "c" * (len(cols) - 1) + "@{}}", "\\toprule",
                 " & ".join(cols) + " \\\\", "\\midrule"]
        for ds in DS:
            bb = s[(s["dataset"] == ds) & (s["model"] == "bgebase")]["ndcg@10"]
            if not len(bb):
                continue
            row = [DS_LABEL[ds], fmt(bb.iloc[0])]
            for rr, k in [("ce-minilm", 50), ("bge-reranker-base", 20)] + ([("bge-reranker-base", 50)] if has50 else []):
                sub = r[(r["dataset"] == ds) & (r["base"] == "bgebase") & (r["reranker"] == rr) & (r["k"] == k)]
                row.append(fmt(sub["ndcg@10"].iloc[0]) if len(sub) else "--")
            lines.append(" & ".join(row) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "supp_rerank.tex").write_text("\n".join(lines), encoding="utf-8")

    print("wrote latex tables to", OUT)
    print("main rows:", len(rows))


if __name__ == "__main__":
    main()
