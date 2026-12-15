"""
test_embeddings.py
------------------
Sanity test for the Embedder wrapper using real chunks from chunks.jsonl.
Checks:
  - vector dimensions and dtype
  - normalization (dot product of a vector with itself ~= 1.0)
  - cross-lingual similarity works (EN query vs EN/AR passages)
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder  # noqa: E402


def load_chunks(path: Path, limit: int = 200):
    chunks = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
            if len(chunks) >= limit:
                break
    return chunks


def main() -> None:
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    chunks = load_chunks(chunks_path)

    print(f"Loaded {len(chunks)} chunks")

    embedder = Embedder()
    print(f"Embedder dim: {embedder.dim}, device: {embedder.device}")

    # Embed all chunks as passages
    passage_vecs = embedder.embed_passages(c["content"] for c in chunks)
    print(f"Passage matrix: {passage_vecs.shape}, dtype: {passage_vecs.dtype}")

    # Check normalization on first row
    norm = float(np.linalg.norm(passage_vecs[0]))
    print(f"First vector norm: {norm:.4f} (expected ~1.0)")

    # Cross-lingual probe
    en_query = "How many free withdrawals does the Smart Saver account get?"
    ar_query = "كم عدد عمليات السحب المجانية في حساب التوفير الذكي؟"

    q_en = embedder.embed_query(en_query)
    q_ar = embedder.embed_query(ar_query)

    sims_en = passage_vecs @ q_en
    sims_ar = passage_vecs @ q_ar

    top_en = int(np.argmax(sims_en))
    top_ar = int(np.argmax(sims_ar))

    print("\nEN query top hit:")
    print(f"  score : {sims_en[top_en]:.4f}")
    print(f"  id    : {chunks[top_en]['chunk_id']}")
    print(f"  sect  : {chunks[top_en]['section']}")
    print(f"  text  : {chunks[top_en]['content'][:120]!r}")

    print("\nAR query top hit:")
    print(f"  score : {sims_ar[top_ar]:.4f}")
    print(f"  id    : {chunks[top_ar]['chunk_id']}")
    print(f"  sect  : {chunks[top_ar]['section']}")
    print(f"  text  : {chunks[top_ar]['content'][:120]!r}")

    assert passage_vecs.dtype == np.float32
    assert passage_vecs.shape[1] == embedder.dim
    assert abs(norm - 1.0) < 1e-3
    print("\nEmbedder OK")


if __name__ == "__main__":
    main()