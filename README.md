# Scaling or Composing? A Budget–Accuracy Study of Training-Free Zero-Shot Retrieval

Code and result artifacts for the course paper *“Scaling or Composing? A
Budget–Accuracy Study of Training-Free Zero-Shot Retrieval”* (Information
Retrieval and Artificial Intelligence, final assignment, 2026).

Repository: <https://github.com/moqi522/scaling-or-composing-retrieval>

The repository contains everything needed to reproduce the paper’s tables and
figures from public datasets and public model checkpoints. All encoders are
frozen; no training is performed.

## What is inside

```
src/                    core library
  beir_utils.py         BEIR loading + nDCG@10 / Recall@100 + paired bootstrap
  encoders.py           encoder registry, local model loading, cached score matrices
  bm25_utils.py         BM25 baseline (k1=0.9, b=0.4, Porter stemming, 33 stopwords)
  fusion.py             z-score / min-max / RRF / Borda normalisation and fusion
scripts/
  run_scores.py         compute cached scores for BM25 / dense encoders
  run_rerank.py         cross-encoder reranking over top-k candidates
  analyze.py            singles, ensembles, fusion operators, sparse–dense hybrids
  lodo.py               leave-one-dataset-out weight selection
  complementarity.py    pairwise diversity vs ensemble-gain analysis
  extra_analyses.py     RRF hybrids, threshold sensitivity, rerank predictors, query counts
  bootstrap.py          paired bootstrap tests for the main comparisons
  make_figures.py       regenerate the paper figures
  make_latex_tables.py  generate LaTeX table fragments from the CSVs
  collect_costs.py      aggregate measured encoding costs
  export_hf_beir.py     export SciDocs from the HF mirror into BEIR format
results/
  tables/               CSV tables behind every paper table
  per_query/            per-query nDCG@10 arrays for all systems (for statistical tests)
  rerank/               saved reranked top-100 rankings
  meta/                 encode times, model metadata, per-run summary JSON
paper/                  CVPR 2026 LaTeX source and compiled PDF (paper/main.pdf)
figures/                generated figure PDFs
aris_artifacts/         ARIS workflow artifacts (idea report, experiment plan, reviews)
                        and the pilot scripts behind the negative results
```

## Setup

```bash
python -m pip install -r requirements.txt
# PyTorch with CUDA is recommended; the reranking code falls back to CPU.
# Models are loaded from disk when available and otherwise fetched with
# sentence-transformers (set HF_ENDPOINT=https://hf-mirror.com if needed).
# Environment variables (all optional; defaults are relative to D:\aris):
#   ARIS_MODELS   model cache / local model directories
#   BEIR_ROOT     directory containing BEIR-format datasets
#   ARIS_CACHE    directory for cached score matrices
#   ARIS_PROJECT  project root containing results/ (default: this repo)
```

Datasets can be obtained from the official BEIR release
(`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/`).
SciDocs can also be exported from the Hugging Face mirror with
`python scripts/export_hf_beir.py scidocs`.

## Reproducing the results

```bash
# 1. Cache retrieval scores for every (dataset, model) pair
python scripts/run_scores.py --datasets scifact nfcorpus arguana fiqa scidocs \
    --models bm25 minilm e5small bgesmall e5base bgebase
# BGE-large was evaluated on the three smaller datasets (see paper, Table 4)
python scripts/run_scores.py --datasets scifact nfcorpus arguana --models bgelarge

# 2. Cross-encoder reranking (top-50 for CE-MiniLM; BGE reranker top-20/top-50)
python scripts/run_rerank.py --datasets scifact nfcorpus arguana fiqa scidocs \
    --bases bgebase e5base+bgebase --k 50
python scripts/run_rerank.py --datasets scifact nfcorpus arguana fiqa scidocs \
    --bases bm25 --k 50
python scripts/run_rerank.py --datasets scifact nfcorpus arguana fiqa scidocs \
    --bases bgebase --reranker bge-reranker-base --k 20
python scripts/run_rerank.py --datasets scifact nfcorpus \
    --bases bgebase --reranker bge-reranker-base --k 50
# depth ablation (CE-MiniLM, k = 10/25/100) is run analogously with --k

# 3. Tables (singles, ensembles, fusion operators, hybrids, LODO, complementarity)
python scripts/analyze.py
python scripts/lodo.py
python scripts/complementarity.py
python scripts/extra_analyses.py
python scripts/bootstrap.py
python scripts/collect_costs.py
python scripts/make_latex_tables.py     # writes paper/tables/*.tex

# 4. Figures (then copy figures/*.pdf to paper/figures/ for LaTeX)
python scripts/make_figures.py
```


All steps are deterministic given the cached score matrices. Score matrices
are large (~0.9 GB for all 5 datasets × 6 encoders) and are therefore *not*
committed to the repository: step 1 regenerates them with `scripts/run_scores.py`.
The committed per-query nDCG@10 arrays (`results/per_query/`), result tables
(`results/tables/`), rerank outputs (`results/rerank/`), and metadata
(`results/meta/`) are sufficient to run `bootstrap.py`, `make_figures.py`, and
to verify every number in the paper without re-encoding documents. `analyze.py`,
`lodo.py`, and `complementarity.py` additionally require the score matrices
produced by step 1.

## ARIS workflow

The paper was produced following the ARIS methodology
(`https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep`):
idea discovery with cheap pilots, a claim-driven experiment plan, result-to-claim
checks, independent review rounds, and pre-submission number/citation audits.
Artifacts are in `aris_artifacts/`; adaptations to the local single-GPU setup
are documented in `aris_artifacts/ARIS_USAGE.md`.

## License

MIT (code). Datasets and model checkpoints retain their original licenses.
