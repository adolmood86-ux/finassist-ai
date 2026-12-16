"""
context_builder.py
------------------
Turn reranked retrieval results into a clean, citation-ready context
for the LLM.

Responsibilities:
  - Drop candidates below the router's min_rerank_score, while always
    keeping at least the top-2 candidates when available (guards against
    overly aggressive filtering on multi-part / follow-up queries).
  - Enforce source diversity when multi_doc=True (e.g. comparisons).
  - Format each kept chunk with a numbered source tag [S1], [S2], ...
  - Respect a maximum context length in characters.
  - Return both the formatted context and the source metadata list.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

from generation.router import RouteDecision


@dataclass
class BuiltContext:
    formatted: str
    sources: List[Dict]
    num_chunks: int
    total_chars: int
    dropped_by_score: int

    def to_dict(self) -> Dict:
        return {
            "formatted": self.formatted,
            "sources": self.sources,
            "num_chunks": self.num_chunks,
            "total_chars": self.total_chars,
            "dropped_by_score": self.dropped_by_score,
        }


class ContextBuilder:
    """Build a citation-ready context string from reranked results."""

    def __init__(
        self,
        max_context_chars: int = 3000,
        fallback_to_top1: bool = True,
    ) -> None:
        self.max_context_chars = max_context_chars
        self.fallback_to_top1 = fallback_to_top1

    # ---------- Helpers ----------
    @staticmethod
    def _ensure_multi_doc(candidates: List[Dict], target_docs: int = 2) -> List[Dict]:
        """If the top candidates come from a single doc, promote the best chunk
        from another doc into the selection (keeps original relative order)."""
        if len({c["chunk"]["doc_id"] for c in candidates}) >= target_docs:
            return candidates

        seen_docs = {candidates[0]["chunk"]["doc_id"]}
        promoted: List[Dict] = []
        rest: List[Dict] = []
        for c in candidates:
            if c["chunk"]["doc_id"] not in seen_docs and len(seen_docs) < target_docs:
                promoted.append(c)
                seen_docs.add(c["chunk"]["doc_id"])
            else:
                rest.append(c)
        return promoted + rest

    # ---------- Public API ----------
    def build(
        self,
        decision: RouteDecision,
        reranked: List[Dict],
    ) -> BuiltContext:
        if not reranked:
            return BuiltContext(
                formatted="",
                sources=[],
                num_chunks=0,
                total_chars=0,
                dropped_by_score=0,
            )

        # 1) Filter by score threshold, but always keep at least the top 2
        #    available candidates so follow-ups / multi-part queries do not
        #    end up with a single context chunk.
        kept = [r for r in reranked if r["score"] >= decision.min_rerank_score]
        dropped = len(reranked) - len(kept)

        min_keep = min(2, len(reranked))
        if len(kept) < min_keep:
            kept = reranked[:min_keep]
            dropped = len(reranked) - len(kept)

        # 2) Safety fallback if threshold logic produced an empty list
        if not kept and self.fallback_to_top1:
            kept = reranked[:1]

        # 3) Respect top_k from router
        if decision.top_k > 0:
            kept = kept[: decision.top_k]

        # 4) Multi-doc diversity for comparisons
        if decision.multi_doc and len(kept) > 1:
            kept = self._ensure_multi_doc(kept, target_docs=2)

        # 5) Format with source tags and enforce char budget
        blocks: List[str] = []
        sources: List[Dict] = []
        total_chars = 0

        for idx, r in enumerate(kept, start=1):
            c = r["chunk"]
            header = (
                f"[S{idx}] doc={c['doc_id']} | lang={c['lang']} | "
                f"section={c['section']}"
            )
            block = f"{header}\n{c['content']}"
            if total_chars + len(block) > self.max_context_chars and blocks:
                break
            blocks.append(block)
            total_chars += len(block)
            sources.append({
                "tag": f"S{idx}",
                "chunk_id": r["chunk_id"],
                "doc_id": c["doc_id"],
                "lang": c["lang"],
                "section": c["section"],
                "score": r["score"],
            })

        formatted = "\n\n---\n\n".join(blocks)
        return BuiltContext(
            formatted=formatted,
            sources=sources,
            num_chunks=len(blocks),
            total_chars=total_chars,
            dropped_by_score=dropped,
        )