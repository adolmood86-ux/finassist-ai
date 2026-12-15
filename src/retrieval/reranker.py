"""
reranker.py
-----------
Cross-encoder reranker with metadata-based deduplication.

Dedup rule:
  Two candidates are considered duplicates iff they share the same
  (doc_id, chunk_index). This keeps EN/AR duplicates under control
  without dropping genuinely related chunks from different documents.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from sentence_transformers import CrossEncoder

import config


class Reranker:
    """Cross-encoder reranker with metadata-based dedup."""

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu") -> None:
        self.model_path = model_path or config.get_reranker_path()
        self.device = device
        self.model = CrossEncoder(self.model_path, device=device)

    def rerank(
        self,
        query: str,
        results: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:
        if not results:
            return []

        pairs = [(query, r["chunk"]["content"]) for r in results]
        scores = self.model.predict(pairs)

        ranked = sorted(
            ((r, float(s)) for r, s in zip(results, scores)),
            key=lambda x: x[1],
            reverse=True,
        )

        seen_keys = set()
        kept: List[Dict] = []
        for r, s in ranked:
            key = (r["chunk"]["doc_id"], r["chunk"]["chunk_index"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            kept.append({
                "score": s,
                "chunk_id": r["chunk_id"],
                "chunk": r["chunk"],
            })
            if len(kept) >= top_k:
                break
        return kept