# CITATION AUDIT — `\cite` keys, metadata, and context

**Scope.** All 41 distinct `\cite` keys used in `paper/sec/*.tex`; bibliography
`paper/main.bib` (42 entries; `prf_enough` is uncited and not emitted).

**Method.**
1. Every entry was generated programmatically from the arXiv API or Crossref
   (`D:\aris\build_bib.py`), not written from memory.
2. A key-coverage check (`check_cites.py`) confirmed 41 used keys → 41
   `\bibitem`s, zero missing.
3. A zero-context auditor read the PDF and checked citation contexts against
   the titles/venues in `main.bib`; three 2026 arXiv entries (Fusion Tax
   `2610.30612`, model souping `2610.14816`, SciRet `2608.03860`) were
   re-fetched from arXiv to confirm authors/titles.
4. A fresh-context Round-2 reviewer checked that each cited claim is supported
   by the cited work; it flagged only `beir_brewing` (borderline but
   appropriate for incomplete/pooled BEIR qrels) and a truncated FiQA title.

**Fixes.** FiQA title completed to *WWW'18 Open Challenge: Financial Opinion
Mining and Question Answering*; Fusion Tax gloss softened to avoid implying it
only reports equal-weight fusion.

**Verdict:** PASS — 41/41 keys resolve; metadata verified from primary
sources; no context-inappropriate citation remains.
