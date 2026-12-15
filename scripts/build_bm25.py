"""
build_bm25.py
-------------
Build and persist the BM25 retriever from data/processed/chunks.jsonl.

Output:
    data/processed/bm25_index/chunks_store.jsonl
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retrieval.bm25_retriever import BM25Retriever  # noqa: E402


def load_chunks(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    out_dir = PROJECT_ROOT / "data" / "processed" / "bm25_index"

    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing {chunks_path}. Run test_chunker.py first.")

    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks")

    retriever = BM25Retriever()
    retriever.build(chunks)
    retriever.save(out_dir)
    print(f"Saved BM25 store to {out_dir}")


if __name__ == "__main__":
    main()