# Research Brief

**Course:** Information Retrieval and Artificial Intelligence — final assignment ("ARIS-built paper")
**Student:** Hui Cheng (成晖), Beijing University of Posts and Telecommunications, 2026111252
**Date:** 2026-12-15
**Target venue template:** CVPR 2026 (LaTeX author kit, `CVPR2026-v1(latex)`)

## Goal
Independently complete an English research paper built with the ARIS workflow
(https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep). The paper must
report *complete experimental results* and be accompanied by a public GitHub code
repository. Grading: AI review + TA review.

## Constraints
- Single local machine: Windows 11, i7-12700H, 16 GB RAM, NVIDIA RTX 3050 Laptop
  (4 GB VRAM). CUDA-enabled PyTorch 2.9.1 available.
- No paid LLM API budget; local models and public datasets only.
- Wall-clock: assignment starts 2026-12-11, deadline 2026-12-20 23:59.
- Everything must be reproducible from the public GitHub repository (scripts,
  configuration, cached result files for verification).

## Research direction (initial)
Zero-shot retrieval is the first stage of modern RAG and search systems. Given a
fixed compute/parameter budget, a practitioner can spend it in several ways:
(1) a larger dense encoder, (2) an ensemble of smaller frozen encoders,
(3) adding a sparse lexical retriever (hybrid retrieval), (4) a cross-encoder
reranker. Which lever gives the best return, and when? The literature studies
each lever in isolation (BEIR, fusion functions, scaling laws, reranking) but
offers few *controlled, budget-normalised* comparisons across levers on the same
datasets and hardware.

## Practical assets
- BEIR datasets (official test splits): SciFact, NFCorpus, ArguAna, FiQA-2018, SciDocs.
- Open embedding models: all-MiniLM-L6-v2 (22.7M), E5-small-v2 (33.4M),
  BGE-small-en-v1.5 (33.4M), E5-base-v2 (109.5M), BGE-base-en-v1.5 (109.5M),
  BGE-large-en-v1.5 (335.1M).
- Cross-encoder reranker: ms-marco-MiniLM-L-6-v2 (22.7M).
- Sparse baseline: BM25 with Lucene-style tokenisation (Porter stemming, 33-word
  stopword list) and Anserini parameters (k1=0.9, b=0.4).

## Evaluation criteria (what the paper must convince)
1. Every claim is backed by a complete table/figure over all five datasets with
   per-query statistics (paired bootstrap), not a single cherry-picked dataset.
2. Cost is measured, not asserted: encoder parameter counts plus measured
   encoding/query time on the same machine.
3. Weight tuning never sees the target test set: leave-one-dataset-out (LODO)
   selection is used for all tuned fusion weights; in-target oracle weights are
   reported only as an upper bound.
4. The study is honest about where a lever fails.
