# NARRATIVE REPORT — Claims, Evidence, and Caveats

**Stage:** end of experiments, before/alongside paper writing (ARIS Stage 4).
**All numbers below are traceable to `results/tables/*.csv`; the paper numbers
are generated from the same files by `scripts/make_latex_tables.py`.**

## Problem anchor
Training-free zero-shot retrieval pipelines compose frozen components (BM25,
bi-encoders, fusion, cross-encoders). Given a fixed neural-parameter budget,
which lever gives the best return, and when?

## Claims and evidence status

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | Encoder scale is the most reliable single lever but saturates beyond ~109M and is model/domain dependent. | BGE-small 33.4M 0.420 → BGE-base 109.5M 0.439; BGE-large 335.1M +0.51 over base on 3 datasets (SciFact 0.742→0.746, NFCorpus 0.375→0.383, ArguAna 0.456→0.460); E5-base < BGE-small; MiniLM beats E5-base on ArguAna and SciDocs. | **Supported** (bge-large only 3 datasets) |
| C2 | Dense ensembling pays only when members have comparable accuracy. | 65 dataset–pair cells; gap < 3 pts: n=33, mean Δ +1.32 pts, positive 30/33; gap ≥ 3 pts: n=32, mean Δ −0.29, positive 12/32. Within-dataset r(Δ, gap) −0.93…−0.53; r(Δ, Jaccard) inconsistent −0.65…+0.36; partial r(Δ,Jaccard|gap) −0.43 (p<0.001). | **Supported** |
| C3 | Equal-weight z-score fusion is a strong default for dense ensembles; rank fusion (RRF/Borda) is ~1 pt worse; LODO weights do not reliably beat equal weights. | strong-pair: z .4446 ≈ minmax .4442 > RRF .4354 ≈ Borda .4356; small-trio z .4324 > RRF .4245 > Borda .4215; pair LODO .4416 < equal .4446 < oracle .4521; trio LODO .4346 > equal .4310 < oracle .4381. | **Supported** |
| C4 | A small BM25 weight (≈0.1) is a robust zero-parameter gain; equal-weight sparse+dense is harmful; LODO BM25 weight transfers near-oracle. | BM25+BGE-base 0.439→0.450 at w=.1 (per dataset: SciFact +1.93, NFC +1.41, FiQA +1.70, SciDocs +0.12, ArguAna −0.08); strong-pair .445→.451; small-trio .432→.443; LODO bm25+pair .4519 vs oracle .4527 vs fixed0.1 .4507 vs equal .4189; naive equal BM25+BGE-base .4008. | **Supported** |
| C5 | Reranking obeys a quality threshold: a 22.7M MS MARCO cross-encoder helps BM25 on all 5 datasets but hurts strong dense first stages; a 278M BGE reranker also hurts. | BM25+CE: +1.15/+2.86/+1.56/+9.23/+1.54 (macro +3.27, sig on 4/5, SciFact p=0.42); BGE-base+CE: −4.09/−1.50/−13.25/−2.16/−3.38 (macro −4.88, 5/5 sig); pair+CE macro −5.48 (5/5 sig); CE depth on SciFact 0.723/0.708/0.701/0.693 (k=10/25/50/100) vs .742; BGE-reranker k20 macro .388 vs base .439 (hurts all 5; 4/5 sig). | **Supported** |
| C6 | The budget–accuracy frontier contains composite configurations that beat single encoders at similar/lower parameter cost. | BM25+small-trio 89.5M .443 > BGE-base 109.5M .439; BM25+BGE-base 109.5M .450; BM25+E5-b+BGE-b 219M .452 (best macro); BGE-large not on 5-dataset frontier. | **Supported** |
| C7 | (Pilot, killed) Disagreement alone predicts ensemble gains. | Weak/inconsistent within datasets; only the parity gate is robust. | **Retracted** (reworded in paper) |
| C8 | (Pilot, killed) Test-time centering/whitening, layer fusion, field fusion, small-LLM expansion, confidence-adaptive weighting. | Negative pilots recorded in `idea-stage/IDEA_REPORT.md`. | **Negative** |

## What the paper must NOT say
- Do not say "ensembles match or beat a larger encoder at equal budget" in
  general: only the 89.5M small-trio+BM25 vs 109.5M BGE-base comparison
  supports a budget-matched win by 0.4 points (and small-trio alone loses).
- Do not say "the best reranker helps": both tested rerankers fail to improve
  on strong dense first stages, even on top-20 candidates.
- Do not claim cross-family review: the independent reviews used fresh-context
  agents in the same environment (documented as an adaptation).
- Do not treat the 335M BGE-large average as comparable to 5-dataset averages.

## Known limitations (for Section 6)
5 English BEIR datasets; six open encoders from three families; one reranker
family (two sizes); frozen models only; parameter count is a proxy for cost
(measured times reported for one GPU; pure-Python BM25 not optimised);
dataset–pair cells not independent; BEIR qrel incompleteness/pooling.

## Artifacts
- Tables: `results/tables/` (singles, ensembles, norm_ablation, hybrids, lodo,
  complementarity, rerank, bootstrap, costs, pareto_*).
- Per-query arrays: `results/per_query/`.
- Figures: `figures/` → `paper/figures/`.
- Paper: `paper/main.tex` (+ `sec/`, `tables/`, `main.bib`).
- ARIS artifacts: `aris_artifacts/`, `review-stage/`.
