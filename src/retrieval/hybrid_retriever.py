"""
hybrid_retriever.py
-------------------
Hybrid retrieval combining dense (FAISS) and lexical (BM25) results via
Reciprocal Rank Fusion (RRF).

RRF formula:
    score(d) = sum_{retriever r} 1 / (k + rank_r(d))
with default k=60 (Cormack et al., 2009). Score-free and robust to
mismatched score scales between dense and lexical retrievers.
"""
from __future__ import annotations

from typing import Dict, List

from indexing.embeddings import Embedder
from indexing.faiss_index import FaissIndex
from retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """Fuse FAISS (dense) + BM25 (lexical) with Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedder: Embedder,
        dense: FaissIndex,
        bm25: BM25Retriever,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.dense = dense
        self.bm25 = bm25
        self.rrf_k = rrf_k

        # Canonical chunk lookup (same chunks for both retrievers)
        self._chunks_by_id: Dict[str, Dict] = {
            c["chunk_id"]: c for c in dense.chunks
        }

    def search(
        self,
        query: str,
        k: int = 5,
        candidate_k: int = 20,
    ) -> List[Dict]:
        """Run dense + BM25, fuse via RRF, return top-k."""
        # 1) Dense candidates
        q_vec = self.embedder.embed_query(query)
        dense_results = self.dense.search(q_vec, k=candidate_k)

        # 2) Lexical candidates
        bm25_results = self.bm25.search(query, k=candidate_k)

        # 3) RRF fusion over 1-indexed ranks
        rrf_scores: Dict[str, float] = {}
        for rank, r in enumerate(dense_results, start=1):
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, r in enumerate(bm25_results, start=1):
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

        results: List[Dict] = []
        for cid, score in ranked:
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue
            results.append({
                "score": float(score),
                "chunk_id": cid,
                "chunk": chunk,
            })
        return results