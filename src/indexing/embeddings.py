"""
embeddings.py
-------------
Wrapper around the local multilingual-e5-small SentenceTransformer.

Responsibilities:
  - Enforce the E5 prefixes ("query: " for queries, "passage: " for documents).
  - Always return L2-normalized float32 numpy arrays ready for FAISS.
  - Cache the underlying SentenceTransformer instance.
"""
from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

import config


class Embedder:
    """Local multilingual embedder built on multilingual-e5-small."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path or config.get_embeddings_path()
        self.device = device
        self.model = SentenceTransformer(self.model_path, device=device)
        self.dim = self.model.get_embedding_dimension()    

    # ---------- Internal helpers ----------
    def _encode(self, texts: List[str], batch_size: int) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    # ---------- Public API ----------
    def embed_passages(
        self,
        passages: Iterable[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embed document chunks (adds 'passage: ' prefix)."""
        texts = [config.E5_PASSAGE_PREFIX + p for p in passages]
        return self._encode(texts, batch_size=batch_size)

    def embed_queries(
        self,
        queries: Iterable[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embed search queries (adds 'query: ' prefix)."""
        texts = [config.E5_QUERY_PREFIX + q for q in queries]
        return self._encode(texts, batch_size=batch_size)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Returns shape (dim,)."""
        return self.embed_queries([query])[0]