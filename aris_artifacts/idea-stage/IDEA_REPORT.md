# IDEA_REPORT — Idea Discovery Stage (ARIS Workflow 1)

**Direction:** training-free retrieval pipelines for zero-shot search.
**Run date:** 2026-12-15.
**Procedure (adapted from ARIS `/idea-discovery`):** literature scan on arXiv
(24 + 40 keyword queries, 2021–2026; 80+ papers screened) → 7 candidate ideas →
cheap pilots on cached BEIR SciFact embeddings → gap/novelty check → ranking.

## 1. Landscape observations (what is already crowded, 2026)

| Topic | Closest recent work | Verdict |
|---|---|---|
| Sparse–dense hybrid fusion | Fusion Tax (arXiv:2610.30612); Fusion Functions (2210.11934); DAT (2503.23013); adaptive fusion limits (2608.00183) | saturated |
| Document chunking | 2602.16974; 2608.16586; 2603.06976 | saturated |
| Query-performance-prediction routing | 2601.17339; 2604.22661 | active / crowded |
| Conformal / adaptive-k retrieval | 2511.17908; 2506.08479 | crowded |
| Test-time adaptation for retrieval | 2609.27688 (visual documents); 2608.12569 | narrow gap |
| Scaling laws for dense retrieval | 2403.18684 (training scaling); 2012.14210 (index size); 2505.24279 (robustness) | training-focused |
| Cost-aware retrieval study | SciRet 2608.03860 (scientific RAG only) | no general budget study |

## 2. Candidate ideas and pilot outcomes

All pilots used SciFact (official test qrels where noted) with frozen encoders.
Negative pilots were kept as anti-repetition memory (ARIS research-wiki pattern).

| # | Idea | Pilot | Outcome |
|---|---|---|---|
| C1 | Test-time corpus centering / whitening of query and document embeddings | MiniLM raw 0.6561 vs doc-centering 0.6583, query-centering 0.6272; E5-small raw 0.6789 vs both-center 0.6585 (all-qrels split) | **killed** — inconsistent, often hurts |
| C2 | Layer-wise retrieval & training-free layer fusion | MiniLM layers 0–6: 0.187, 0.054, 0.041, 0.062, 0.097, 0.185, **0.656**; layer-6+layer-5 fusion 0.624; all-layer average 0.296 | **killed** — last layer dominates |
| C3 | Title vs. body field-aware fusion | title-only 0.5646, body-only 0.6465, concat 0.6561, best score fusion 0.6565 | **killed** — no headroom |
| C4 | Small-LLM (Qwen2.5-3B) query expansion / HyDE | 60 queries: baseline 0.6501; +3 paraphrases 0.6244; HyDE 0.6329; 0.5 query + 0.5 HyDE 0.6447 | **killed** — 3B model too weak here |
| C5 | Confidence-adaptive weighting of a dense ensemble | fixed z-score fusion 0.7104; best sigmoid/Boltzmann confidence weighting 0.7089 | **killed** — fixed calibration wins |
| C6 | Query-adaptive sparse–dense fusion (QPP gating) | literature: 2608.00183 already reports null result for lightweight routers; 2601.17339 uses QPP priors for fusion | **parked** — overlap + likely null |
| C7 | **Budget–accuracy allocation across scaling, dense ensembles, sparse hybrid, and reranking** | MiniLM 0.6561 + E5-small 0.6789 → z-score ensemble 0.7104 (+3.1 pts) on all-qrels split | **selected** — clean gap, positive signal, five levers comparable on the same data |

## 3. Novelty check for the selected idea (C7)

- 2403.18684 studies *training* scaling laws for dense retrieval (model + data
  size during training), not test-time composition of frozen components.
- 2210.11934 and 2610.30612 compare fusion functions / diagnose per-query losses
  in sparse–dense hybrid retrieval; they do not compare ensembling, encoder
  scaling, and reranking under one parameter budget.
- 2608.03860 ("SciRet") is a compute-aware retrieval/reranking study restricted
  to scientific RAG; our study spans biomedical, nutrition, argument, finance,
  and citation domains and covers dense–dense ensembles and LODO weight transfer.
- 2309.09403 / 2402.04853 study *choosing one* retriever, not allocating a
  budget across composition operators with cross-encoder reranking.
- No prior work found that reports the same controlled 5-dataset × 6-encoder ×
  {scale, ensemble, sparse, rerank} matrix with LODO weight selection and
  paired-bootstrap tests.

**Novelty verdict:** incremental but genuine; the contribution is an empirical
resource + budget-conditioned guidance, not a new architecture.

## 4. Ranked ideas (after pilots)

1. **C7 — Budget–accuracy study of training-free zero-shot retrieval** (selected):
   feasibility HIGH, signal POSITIVE, novelty MEDIUM.
2. C6 — QPP-gated adaptive fusion: feasibility HIGH, signal likely NULL, novelty LOW (overlap).
3. C1 — test-time whitening: feasibility HIGH, signal NEGATIVE, novelty MEDIUM.
4. C4 — small-LLM expansion: feasibility MEDIUM (slow), signal NEGATIVE, novelty LOW.
5. C2/C3/C5 — killed.

## 5. Selected anchor claim (to be tested defensively)

> Under a fixed neural-parameter budget, *where* the budget is spent — a larger
> frozen bi-encoder, a heterogeneous dense ensemble, a sparse–dense hybrid, or a
> cross-encoder reranker — changes zero-shot retrieval quality in systematic and
> predictable ways; we map those trade-offs and quantify which combinations are
> Pareto-optimal on five BEIR datasets.

Anti-claim to rule out: "the best configuration is simply the largest single
model"; we will report the frontier, including cases where this holds.
