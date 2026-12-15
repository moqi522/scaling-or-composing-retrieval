"""Export BEIR-format datasets from HuggingFace mirrors (corpus/queries from BeIR/*,
qrels from mteb/* default config)."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"D:\aris\hfhome")
os.environ.setdefault("BEIR_ROOT", r"D:\aris\data\beir")

from datasets import load_dataset

ROOT = Path(os.environ["BEIR_ROOT"])


def export(name: str, corpus_cfg: str, query_cfg: str, qrels_name: str):
    out = ROOT / name
    (out / "qrels").mkdir(parents=True, exist_ok=True)
    corpus = load_dataset(corpus_cfg, "corpus", split="corpus")
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps({"_id": str(r["_id"]), "title": r.get("title") or "",
                                "text": r.get("text") or ""}) + "\n")
    queries = load_dataset(query_cfg, "queries", split="queries")
    with open(out / "queries.jsonl", "w", encoding="utf-8") as f:
        for r in queries:
            t = r.get("text") or ""
            if r.get("title"):
                t = (r["title"] + " " + t).strip()
            f.write(json.dumps({"_id": str(r["_id"]), "text": t}) + "\n")
    qrels = load_dataset(qrels_name, "default", split="test")
    with open(out / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for r in qrels:
            f.write(f"{r['query-id']}\t{r['corpus-id']}\t{int(r['score'])}\n")
    print(name, "corpus", len(corpus), "queries", len(queries), "qrels", len(qrels), flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["scidocs"]
    if "scidocs" in which:
        export("scidocs", "BeIR/scidocs", "BeIR/scidocs", "mteb/scidocs")
    if "cqadupstack-english" in which:
        export("cqadupstack-english", "BeIR/cqadupstack", "BeIR/cqadupstack",
               "mteb/cqadupstack-english")
