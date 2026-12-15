"""Compute and cache retrieval scores for BM25 and dense encoders.

Usage:
    python scripts/run_scores.py --datasets scifact nfcorpus --models bm25 minilm e5small
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from beir_utils import DATASETS  # noqa: E402
from bm25_utils import compute_bm25  # noqa: E402
from encoders import MODELS, compute_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--models", nargs="+",
                    default=["bm25", "minilm", "e5small", "bgesmall", "e5base", "bgebase"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for ds in args.datasets:
        if not (Path(os.environ.get("BEIR_ROOT", r"D:\aris\data\beir")) / ds / "corpus.jsonl").exists():
            print(f"SKIP {ds}: corpus not found", flush=True)
            continue
        for m in args.models:
            try:
                if m == "bm25":
                    compute_bm25(ds, force=args.force)
                else:
                    compute_scores(ds, m, force=args.force)
            except Exception as e:
                print(f"FAIL {ds}/{m}: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()


if __name__ == "__main__":
    main()
