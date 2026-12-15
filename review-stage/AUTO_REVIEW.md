# AUTO_REVIEW — independent review log (ARIS `/auto-review-loop` adapted)

**Mode.** Single-model environment: reviewer roles were executed as
*independent, fresh-context subagents* (no access to the author's reasoning).
This preserves the fresh-thread property of ARIS but not its cross-family
property; the adaptation is documented in `aris_artifacts/ARIS_USAGE.md`.

## Round 1 — three independent reviewers on the 20:11 build

| Reviewer | Role | Score | Verdict |
|---|---|---|---|
| A | IR senior area chair (SIGIR/ECIS/TOIS) | **5/10** | borderline, major revision |
| B | Experimental-methods & statistics reviewer | **6.5/10** | revise |
| C | TA / reproducibility audit | **82/100** (provisional) | blocked on GitHub link & audits |

### Principal issues raised (consolidated)
1. Chapter contribution 3 over-claimed that per-query disagreement predicts
   ensemble gains; the evidence is a strength-parity relation with weak
   within-dataset disagreement evidence.
2. Reranking was described only as negative; needed the BM25-vs-dense quality
   threshold, per-query analysis, the 278M reranker, and depth results.
3. Budget axis counts parameters only; reranker invocation multiplicity and
   BM25 query time were not reflected; BM25 missing from the cost table.
4. LODO "equal" baselines for `bm25+*` and the trio were snapped to the nearest
   grid point rather than evaluated at true equal weights; Table 7 was wrong.
5. Factual/consistency errors: "50 cells" vs 65; ArguAna ensemble rerank
   number; BGE-large 3.1× not 3.3×; duplicate ensemble rows broke the Pareto
   point; a dominated dense ensemble sat on the frontier; RRF hybrid control
   was confounded (equal-weight vs tuned-weight comparison).
6. Fixed `w_BM25=0.1` was selected after seeing all datasets while the intro
   said no labels tuned anything; wording needed correction and LODO made
   primary.
7. Missing: BGE-reranker in Table 2/setup; MRR@10 promised but not reported;
   k=50 BGE-reranker column absent from supplement; wrong pair example;
   stale Recall@100 tie explanation; BM25 sanity range overstated.
8. Limitations: multiplicity, winner's curse, checkpoint vintage.
9. `<TBD>` GitHub URL; repository not yet pushed; claimed review-stage files
   did not exist yet (this directory is the resolution).

### Fixes implemented after Round 1
- Recomputed exact equal-weight baselines in `lodo.py`; Table 7 now
  0.445/0.432/0.401/0.422 (equal) and matches `lodo.csv`; text updated.
- Recast the ensemble analysis as a strength-parity relation (33 vs 32 cells,
  +1.32 vs −0.29 points, 30/33 vs 12/32 positive, within-dataset r −0.93…−0.53,
  partial r −0.43, cutoff sensitivity 2–5 points in appendix).
- Reranking rewritten as a quality-threshold result: BM25+CE helps all five
  datasets (+3.3 macro; significant 4/5), dense+CE hurts all stages; 278M BGE
  reranker (top-20) hurts all five (macro 0.439→0.388; top-50 even worse on
  two datasets); per-query analysis moved to appendix with base-zero share.
- Cost accounting rewritten: model-footprint caveat, BM25 row in Table 3,
  reranker pair-cost rows, measured times; 4× encoding ratio on same datasets.
- Fixed Pareto: deduplicated `ensembles.csv`, frontier now
  BM25 → MiniLM → BGE-small → BM25+small-trio → BM25+BGE-base →
  BM25+E5-b+BGE-b (LODO, 0.452); dense ensembles are all dominated.
- Weighted RRF sweep computed and reported (best 0.444 vs z 0.450/0.451);
  equal-weight RRF 0.413 vs z 0.401 acknowledged.
- Intro label-free statement corrected; fixed defaults marked as reference
  points and LODO declared primary; limitation on multiplicity / winner's
  curse / 2020–2024 checkpoints added.
- BGE-reranker added to setup/Table 2; MRR removed from promises; supplement
  gets k=50 column, corrected pair example, BM25 range 0.001–0.015, weighted
  RRF file; threshold-sensitivity details moved to appendix.
- Word-level reconciliation: +1.2 points (not 1.3), 0.406/0.423, 0.384/0.459,
  0.761, 0.413, 2–5 points, 0.05–0.2 BM25 weight range, "more likely to hurt
  than help".
- The paper body was re-fitted to exactly 8 pages (references pp. 9–10,
  appendix pp. 11–12) using the template's recommended microtype and layout
  settings.
- GitHub repository created at
  https://github.com/moqi522/scaling-or-composing-retrieval and populated
  (see final commit).

## Round 2 — fresh-context reviewer on the revised build

**Score: 8/10 — verdict: almost ready.**
The reviewer independently re-derived the headline numbers from `results/tables/*.csv`
and confirmed the Round-1 fixes (strength parity, reranker tables, exact LODO
baselines, 65-cell caption, Pareto fix, weighted RRF, limitations). Remaining
items and resolutions:

| Round-2 item | Resolution |
|---|---|
| Fixed-w framing vs LODO | Intro now says fixed defaults are reference points, not label-free; LODO primary; §5.6 reports small-trio 0.441 LODO; LODO hybrid point added to Fig. 1. |
| 219M LODO point not plotted | Pareto figure and frontier now include `E5-b+BGE-b+BM25 (LODO)` at 0.452; caption explains. |
| "mostly where the base ranker fails" over-claim in §5.5 | Rewritten: helps on 14–28% of queries; positive mean on base-zero queries (+0.02–0.16), negative elsewhere; base-zero are only 12–26% of helped queries. |
| "as likely to hurt as to help" | Changed to "more likely to hurt than to help" (20/32 negative cells). |
| Nits: RRF 0.413; +1.2; 4×; BM25 bounds; 0.761; 2020–2024 | All applied; appendix BM25 bound now "within 0.02 (0.001–0.015)". |

## Zero-context claim & citation audit (final build)

- **Numeric claims:** all headline numbers reproduce from CSVs within ±0.001;
  the two must-fix numeric issues (peak weight wording; 1.3 vs 1.2) and
  optional nits (BM25 bound, "full sweep", ranges, checkpoints) were fixed;
  see `CLAIM_AUDIT.md`.
- **Table/figure references:** PASS (Tables 1–14, Fig. 1 exist; all references
  resolve; no `??`, no overfull boxes).
- **Citations:** PASS (41 cited keys, all resolve; arXiv/Crossref metadata
  verified; no context-inappropriate citations flagged).
- **Placeholders:** GitHub URL now filled; no TODO/TBD remains.

## Final state
- Paper: `paper/main.pdf` (12 pp: 8 body + 2 refs + 2 appendix).
- Repository: https://github.com/moqi522/scaling-or-composing-retrieval
- Verdict: submission-ready.
