# EXPERIMENT_PLAN — Budget–Accuracy Study (ARIS `/experiment-plan` style)

**Problem anchor.** A practitioner building a training-free zero-shot retriever
with a fixed neural-parameter budget must decide where to put the parameters:
a larger bi-encoder, an ensemble of smaller bi-encoders, a sparse lexical
partner (BM25), or a cross-encoder reranker. No controlled comparison exists.

**Primary claim (C-P).** Under an equal neural-parameter budget, composite
pipelines (small ensembles, sparse–dense hybrids, light rerankers) can match or
exceed a single larger bi-encoder on zero-shot retrieval; the best allocation
is budget-dependent and can be read off a cost–accuracy frontier.
**Supporting claim (C-S).** Gains from composition are governed by
complementarity (rank disagreement) between components and are robust only when
fusion weights are calibrated without target labels (LODO).
**Anti-claim to rule out (C-A).** "Just use the largest single encoder." If the
largest encoder dominates every composite at equal parameters, we report that.

## Block 1 — Single-retriever ladder (scale axis)
- Claim: establishes the accuracy–parameter curve for frozen bi-encoders.
- Data: BEIR test splits — SciFact (300 q / 5,183 d), NFCorpus (323 / 3,633),
  ArguAna (1,406 / 8,674), FiQA (648 / 57,638), SciDocs (1,000 / 25,657).
- Systems: BM25 (0 params), MiniLM-L6 (22.7M), E5-small-v2 (33.4M),
  BGE-small-en-v1.5 (33.4M), E5-base-v2 (109.5M), BGE-base-en-v1.5 (109.5M),
  BGE-large-en-v1.5 (335.1M).
- Metrics: nDCG@10 (primary), Recall@100, MRR@10; paired bootstrap vs BGE-base.
- Success criterion: monotone-ish accuracy ladder with documented exceptions
  (E5 on ArguAna); measured encode time and parameter counts.

## Block 2 — Dense–dense ensembles (composition axis)
- Claim C-P/C-S: combining frozen encoders buys accuracy at a parameter cost;
  benefit tracks disagreement, not just individual strength.
- Systems: all pairs and triples of available encoders; full k-encoder ensemble;
  equal-weight z-score fusion (primary), plus minmax / RRF / Borda ablations.
- Analyses: ensemble-scaling curve (k = 1..6); pair heat-map; per-pair
  complementarity (top-10 Jaccard, nDCG correlation) vs fusion gain; per-query
  win/tie/loss and oracle upper bound.
- Success criterion: ensemble > best member on average with per-dataset variance
  explained by complementarity; or honest negative result.

## Block 3 — Fusion operator and weight selection
- Claim C-S: per-query score calibration matters; target-tuned weights are
  optimistic; LODO weights transfer.
- Systems: z, minmax, RRF (k=60), Borda rank fusion; weights {equal, LODO,
  oracle}; grids over weight simplex for pairs/trios; BM25 weights 0–0.5.
- Protocol: for each target dataset, tune weights on the other four datasets;
  apply unchanged to target. In-target oracle reported only as upper bound.
- Success criterion: z/minmax > rank fusion; LODO close to oracle; uniform
  weights near LODO when components are comparable.

## Block 4 — Sparse–dense hybrid (lexical axis)
- Claim: BM25 adds complementary recall only where queries have lexical anchors;
  the optimal BM25 weight varies by dataset.
- Systems: BM25 + each encoder / + pair / + small trio; w_BM25 sweep 0–0.5;
  LODO-selected weights.
- Success criterion: dataset-dependent weight with positive gains on SciFact/
  NFCorpus/SciDocs, near-zero or negative on ArguAna.

## Block 5 — Cross-encoder reranking (precision axis)
- Claim: a 22.7M cross-encoder over the top-k candidates is the best marginal
  use of parameters; gains saturate with k.
- Systems: `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking top-k (k ∈ {10, 25,
  50, 100}) of BGE-base and of the strongest ensemble; cost = pairs scored.
- Success criterion: large nDCG gain at small parameter cost; diminishing
  returns with k; reranked composite is Pareto-optimal.

## Block 6 — Cost model and Pareto decision map
- Claim C-P: compose the measured parameter counts and timings into a
  cost–accuracy frontier; identify Pareto-optimal configurations per budget.
- Metrics: total neural parameters (M), measured encoding time per 1k docs,
  query latency, and nDCG@10.

## Run order and status
1. Cache dense/BM25 scores for 5 datasets × 6 encoders (DONE: SciFact, NFCorpus,
   ArguAna; FiQA in progress; SciDocs queued).
2. BGE-large scores on 5 datasets (queued).
3. Cross-encoder reranking top-50 for BGE-base and E5-base+BGE-base on 5
   datasets; k-depth ablation on SciFact + NFCorpus (queued).
4. `analyze.py` → singles/ensembles/norm/hybrids tables (DONE for 3 datasets).
5. `lodo.py` → LODO/oracle/equal weight table (queued).
6. Paired bootstrap on the main table (to run after all scores).
7. Figures: Pareto frontier, ensemble scaling, fusion operators, rerank depth,
   complementarity scatter, per-query win/tie/loss.
8. ARIS audits: result-to-claim, experiment-audit (numbers traceable to
   results/tables/*.csv), paper-claim-audit before submission.

## Risks and mitigations
- OOM on 4 GB GPU: batch sizes 16–64; encoders frozen; verified 1.3 GB peak.
- Slow downloads (BEIR server): mirrored HF datasets for SciDocs (BeIR corpus +
  mteb qrels), local caches under D:\aris.
- Target-label leakage: LODO protocol for all tuned weights; oracle labelled.
- Compute time: detached sequential GPU jobs; per-(dataset, model) cache makes
  the pipeline resumable.
