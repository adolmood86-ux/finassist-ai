"""
faiss_index.py
--------------
Persistent FAISS vector index with aligned chunk metadata.

Design:
  - Inner-product index (IndexFlatIP) on L2-normalized vectors => cosine similarity.
  - Persist both the FAISS index and the chunk records to the same directory,
    so position i in the index always maps to chunk i in the stored JSONL.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np


class FaissIndex:
    """Thin wrapper around faiss.IndexFlatIP with chunk metadata."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict] = []

    # ---------- Build ----------
    def build(self, vectors: np.ndarray, chunks: List[Dict]) -> None:
        """Build a fresh index from (N, dim) vectors and aligned chunk dicts."""
        if vectors.shape[0] != len(chunks):
            raise ValueError(
                f"Vector count ({vectors.shape[0]}) != chunk count ({len(chunks)})"
            )
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Vector dim ({vectors.shape[1]}) != index dim ({self.dim})"
            )

        # Ensure float32 + contiguous + L2-normalized (cosine similarity via IP)
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vecs)

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)
        self.chunks = list(chunks)

    # ---------- Persistence ----------
    def save(self, out_dir: Path) -> None:
        if self.index is None:
            raise RuntimeError("Call build() before save()")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(out_dir / "faiss.index"))
        with (out_dir / "chunks_store.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, in_dir: Path, dim: int) -> "FaissIndex":
        in_dir = Path(in_dir)
        obj = cls(dim)

        index_path = in_dir / "faiss.index"
        chunks_path = in_dir / "chunks_store.jsonl"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Index files not found in {in_dir}. Run build_index.py first."
            )

        obj.index = faiss.read_index(str(index_path))
        with chunks_path.open(encoding="utf-8") as f:
            obj.chunks = [json.loads(line) for line in f]

        if obj.index.ntotal != len(obj.chunks):
            raise RuntimeError(
                f"Alignment error: index has {obj.index.ntotal} vectors "
                f"but store has {len(obj.chunks)} chunks."
            )
        return obj

    # ---------- Search ----------
    def search(self, query_vec: np.ndarray, k: int = 5) -> List[Dict]:
        """Return top-k matches: [{'score': float, 'chunk_id': str, 'chunk': dict}, ...]."""
        if self.index is None:
            raise RuntimeError("Index is not loaded/built")

        q = np.ascontiguousarray(np.atleast_2d(query_vec), dtype=np.float32)
        faiss.normalize_L2(q)

        k = min(k, self.index.ntotal)
        scores, indices = self.index.search(q, k)

        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            results.append({
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "chunk": chunk,
            })
        return results