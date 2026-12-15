"""
bm25_retriever.py
-----------------
Lexical BM25 retriever with bilingual (English + Arabic) tokenization.

Key points:
  - Arabic text is normalized via processing.cleaner.normalize_arabic()
    before tokenization (unifies Alef, Teh Marbuta, removes diacritics).
  - Numbers (e.g. "500", "1,000") are preserved as tokens.
  - Persistence stores the chunk records only; BM25 is rebuilt on load
    (fast for small corpora and avoids pickle compatibility issues).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from rank_bm25 import BM25Okapi

from processing.cleaner import normalize_arabic


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Normalize and tokenize mixed English/Arabic text."""
    normalized = normalize_arabic(text)
    tokens = _TOKEN_RE.findall(normalized)
    # Drop single punctuation-like artifacts; keep numbers and words
    return [t for t in tokens if t]


class BM25Retriever:
    """Wrapper around rank_bm25.BM25Okapi with chunk metadata."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.bm25: BM25Okapi | None = None
        self.chunks: List[Dict] = []

    # ---------- Build ----------
    def build(self, chunks: List[Dict]) -> None:
        self.chunks = list(chunks)
        corpus = [tokenize(c["content"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    # ---------- Persistence ----------
    def save(self, out_dir: Path) -> None:
        if not self.chunks:
            raise RuntimeError("Call build() before save()")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "chunks_store.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, in_dir: Path) -> "BM25Retriever":
        in_dir = Path(in_dir)
        store = in_dir / "chunks_store.jsonl"
        if not store.exists():
            raise FileNotFoundError(
                f"BM25 store not found in {in_dir}. Run build_bm25.py first."
            )
        with store.open(encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        obj = cls()
        obj.build(chunks)
        return obj

    # ---------- Search ----------
    def search(self, query: str, k: int = 5) -> List[Dict]:
        if self.bm25 is None:
            raise RuntimeError("BM25 index is not built/loaded")

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        ranked = sorted(
            ((float(s), i) for i, s in enumerate(scores) if s > 0.0),
            key=lambda x: x[0],
            reverse=True,
        )[:k]

        results: List[Dict] = []
        for score, idx in ranked:
            chunk = self.chunks[idx]
            results.append({
                "score": score,
                "chunk_id": chunk["chunk_id"],
                "chunk": chunk,
            })
        return results