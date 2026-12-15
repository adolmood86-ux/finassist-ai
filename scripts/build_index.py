"""
build_index.py
--------------
Build the FAISS dense index from data/processed/chunks.jsonl and save it to disk.

Output directory:
  data/processed/faiss_index/
    - faiss.index
    - chunks_store.jsonl
"""
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config                                # noqa: E402
from indexing.embeddings import Embedder     # noqa: E402
from indexing.faiss_index import FaissIndex  # noqa: E402


def load_chunks(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    index_dir = PROJECT_ROOT / "data" / "processed" / "faiss_index"

    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing {chunks_path}. Run test_chunker.py first.")

    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks from {chunks_path.name}")

    t0 = time.perf_counter()
    embedder = Embedder()
    vectors = embedder.embed_passages([c["content"] for c in chunks], batch_size=32)
    print(f"Embedded {vectors.shape[0]} passages in {time.perf_counter() - t0:.2f}s "
          f"(dim={vectors.shape[1]})")

    t1 = time.perf_counter()
    index = FaissIndex(dim=embedder.dim)
    index.build(vectors, chunks)
    index.save(index_dir)
    print(f"Built and saved FAISS index in {time.perf_counter() - t1:.2f}s")
    print(f"Index location: {index_dir}")
    print(f"Total vectors : {index.index.ntotal}")


if __name__ == "__main__":
    main()