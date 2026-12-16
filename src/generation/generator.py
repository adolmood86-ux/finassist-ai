"""
generator.py
------------
Orchestrates the full FinAssist RAG pipeline:

    Router -> (Entity-aware Query Expansion from history)
           -> Hybrid Retrieval -> Reranker -> ContextBuilder
           -> PromptBuilder -> LLM -> GenerationResult

Key improvements:
  - History-aware routing (follow-ups are never out_of_scope if history exists).
  - Entity-aware query expansion: extracts known product entities from
    history instead of prepending whole previous turns.
  - Language-filtered history passed to the LLM to avoid language mixing
    and reduce prompt tokens.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterator, List, Optional, Tuple, Union

from generation.context_builder import BuiltContext, ContextBuilder
from generation.llm import LLM, LLMResponse
from generation.prompt_builder import PromptBuilder
from generation.router import QueryRouter, RouteDecision
from indexing.embeddings import Embedder
from indexing.faiss_index import FaissIndex
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker


_CITATION_RE = re.compile(r"\[S(\d+)\]")

_REFUSAL_PHRASES = (
    "couldn't find this information in finnova bank's documents",
    "لم أتمكن من العثور على هذه المعلومة في مستندات بنك",
)

# Coreference cues that require entity resolution from history
_COREF_CUES_EN = re.compile(
    r"\b(it|its|they|them|this|that|these|those|on\s+it|for\s+it|of\s+it|with\s+it)\b",
    re.IGNORECASE,
)
_COREF_CUES_AR = re.compile(
    r"(عليها|عليه|فيه|فيها|لها|له|به|بها|منه|منها|ذلك|تلك|هذه|هذا|نفسها|نفسه|إعفاؤها|اعفاؤها|فائدته|فائدتها)"
)

# Known FinNova entities (used to extract the subject of a follow-up)
_ENTITIES = [
    "Platinum Elite", "Gold Rewards", "FinNova Core",
    "Smart Saver", "Horizon Premium", "Everyday Current",
    "Youth & Student", "Youth and Student", "Youth Account",
    "Personal Loan", "Home Loan", "Mortgage", "Fixed Term",
    "SWIFT", "ATM", "KYC", "OTP", "PIN",
    "البلاتينية النخبة", "الذهبية للمكافآت", "فين نوفا الأساسية",
    "التوفير الذكي", "هورايزون المميز", "الجاري اليومي",
    "الشباب والطلاب", "القرض الشخصي", "التمويل العقاري",
    "شهادة الإيداع", "شهادات الإيداع", "سويفت", "صراف آلي",
]

_AR_CHARS = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHARS = re.compile(r"[A-Za-z]")


@dataclass
class GenerationResult:
    query: str
    answer: str
    route: Dict
    sources: List[Dict]
    citations: List[str]
    invalid_citations: List[str]
    refused: bool
    context_stats: Dict
    timing_ms: Dict[str, float]
    llm_stats: Dict

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class PreparedGeneration:
    query: str
    route: Dict
    sources: List[Dict]
    messages: List[Dict[str, str]]
    context_stats: Dict
    timing_ms: Dict[str, float]
    needs_retrieval: bool


class Generator:
    """Full RAG pipeline orchestrator."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        dense: Optional[FaissIndex] = None,
        bm25: Optional[BM25Retriever] = None,
        reranker: Optional[Reranker] = None,
        llm: Optional[LLM] = None,
        router: Optional[QueryRouter] = None,
        context_builder: Optional[ContextBuilder] = None,
        prompt_builder: Optional[PromptBuilder] = None,
    ) -> None:
        self.embedder = embedder or Embedder()
        self.dense = dense
        self.bm25 = bm25
        self.reranker = reranker or Reranker()
        self.llm = llm or LLM()
        self.router = router or QueryRouter()
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()

        self._hybrid: Optional[HybridRetriever] = None

    # ---------- Lazy wiring ----------
    def _ensure_hybrid(self, dense: FaissIndex, bm25: BM25Retriever) -> None:
        if self._hybrid is None:
            self._hybrid = HybridRetriever(self.embedder, dense, bm25)

    # ---------- Citation validation ----------
    @staticmethod
    def _extract_citations(answer: str) -> List[str]:
        return sorted(
            {f"S{n}" for n in _CITATION_RE.findall(answer)},
            key=lambda s: int(s[1:]),
        )

    @staticmethod
    def _is_refusal(answer: str) -> bool:
        low = answer.lower()
        return any(p in low for p in _REFUSAL_PHRASES)

    # ---------- Entity-aware Query Expansion ----------
    @staticmethod
    def _has_coreference(query: str) -> bool:
        return bool(_COREF_CUES_EN.search(query) or _COREF_CUES_AR.search(query))

    @staticmethod
    def _find_entity_in_history(
        history: Optional[List[Dict[str, str]]],
    ) -> Optional[str]:
        """Find the most recently mentioned known entity in user turns."""
        if not history:
            return None
        for m in reversed(history):
            if m.get("role") != "user":
                continue
            text = (m.get("content") or "").strip()
            if not text:
                continue
            for ent in _ENTITIES:
                if ent.lower() in text.lower():
                    return ent
        return None

    @classmethod
    def _expand_query(
        cls,
        query: str,
        history: Optional[List[Dict[str, str]]],
    ) -> str:
        """
        Only expand when the query contains coreference cues.
        Prefer prepending a known entity (e.g. 'Platinum Elite') found in
        history; otherwise fall back to the last user turn (truncated).
        Never dilute a specific new query with multiple full old turns.
        """
        if not history or not cls._has_coreference(query):
            return query

        entity = cls._find_entity_in_history(history)
        if entity:
            return f"{entity} {query}"

        # Fallback: prepend last user turn, capped to 120 chars
        last_user = None
        for m in reversed(history):
            if m.get("role") == "user" and (m.get("content") or "").strip():
                last_user = m["content"].strip()
                break
        if not last_user:
            return query
        if len(last_user) > 120:
            last_user = last_user[-120:]
        return f"{last_user} {query}"

    # ---------- History filtering for the LLM ----------
    @staticmethod
    def _filter_history_for_llm(
        history: Optional[List[Dict[str, str]]],
        language: str,
        max_messages: int = 4,
    ) -> Optional[List[Dict[str, str]]]:
        """
        Keep only the last max_messages that match the current query language
        (to avoid cross-language prompt pollution and save tokens).
        """
        if not history:
            return None

        def _is_arabic(text: str) -> bool:
            return len(_AR_CHARS.findall(text)) >= len(_LATIN_CHARS.findall(text))

        filtered: List[Dict[str, str]] = []
        for m in history:
            content = m.get("content") or ""
            if language == "ar" and _is_arabic(content):
                filtered.append(m)
            elif language == "en" and not _is_arabic(content):
                filtered.append(m)

        return filtered[-max_messages:] if filtered else None

    # ---------- Stage 1: prepare ----------
    def prepare(
        self,
        query: str,
        dense: FaissIndex,
        bm25: BM25Retriever,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> PreparedGeneration:
        timing: Dict[str, float] = {}

        # 1) History-aware routing
        t0 = time.perf_counter()
        decision: RouteDecision = self.router.route(query, history=history)
        timing["router_ms"] = (time.perf_counter() - t0) * 1000

        # 2) Short-circuit paths
        if not decision.needs_retrieval:
            t_pr = time.perf_counter()
            messages = self.prompt_builder.build(decision, query, context=None)
            timing["prompt_ms"] = (time.perf_counter() - t_pr) * 1000
            return PreparedGeneration(
                query=query,
                route=decision.to_dict(),
                sources=[],
                messages=messages,
                context_stats={
                    "num_chunks": 0,
                    "total_chars": 0,
                    "dropped_by_score": 0,
                },
                timing_ms=timing,
                needs_retrieval=False,
            )

        # 3) Grounded path
        self._ensure_hybrid(dense, bm25)

        t_exp = time.perf_counter()
        retrieval_query = self._expand_query(query, history)
        timing["expansion_ms"] = (time.perf_counter() - t_exp) * 1000

        t_ret = time.perf_counter()
        candidates = self._hybrid.search(retrieval_query, k=decision.candidate_k)
        timing["retrieval_ms"] = (time.perf_counter() - t_ret) * 1000

        t_rr = time.perf_counter()
        reranked = self.reranker.rerank(
            retrieval_query, candidates, top_k=decision.top_k
        )
        timing["rerank_ms"] = (time.perf_counter() - t_rr) * 1000

        t_ctx = time.perf_counter()
        ctx: BuiltContext = self.context_builder.build(decision, reranked)
        timing["context_ms"] = (time.perf_counter() - t_ctx) * 1000

        t_pr = time.perf_counter()
        llm_history = self._filter_history_for_llm(history, decision.language)
        messages = self.prompt_builder.build(
            decision, query, context=ctx, history=llm_history
        )
        timing["prompt_ms"] = (time.perf_counter() - t_pr) * 1000

        return PreparedGeneration(
            query=query,
            route=decision.to_dict(),
            sources=ctx.sources,
            messages=messages,
            context_stats={
                "num_chunks": ctx.num_chunks,
                "total_chars": ctx.total_chars,
                "dropped_by_score": ctx.dropped_by_score,
            },
            timing_ms=timing,
            needs_retrieval=True,
        )

    # ---------- Stage 2: finalize ----------
    def finalize(
        self,
        prepared: PreparedGeneration,
        answer: str,
        llm_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        finish_reason: str = "stop",
    ) -> GenerationResult:
        timing = dict(prepared.timing_ms)
        timing["llm_ms"] = llm_ms
        timing["total_ms"] = sum(v for k, v in timing.items() if k != "total_ms")

        valid_tags = {s["tag"] for s in prepared.sources}
        cited = self._extract_citations(answer)
        invalid = [c for c in cited if c not in valid_tags]

        refused = self._is_refusal(answer) if prepared.needs_retrieval else False

        return GenerationResult(
            query=prepared.query,
            answer=answer,
            route=prepared.route,
            sources=prepared.sources,
            citations=cited,
            invalid_citations=invalid,
            refused=refused,
            context_stats=prepared.context_stats,
            timing_ms=timing,
            llm_stats={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason,
            },
        )

    # ---------- Blocking generation ----------
    def generate(
        self,
        query: str,
        dense: FaissIndex,
        bm25: BM25Retriever,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> GenerationResult:
        prepared = self.prepare(query, dense, bm25, history)

        t_llm = time.perf_counter()
        resp: LLMResponse = self.llm.chat(prepared.messages)
        llm_ms = (time.perf_counter() - t_llm) * 1000

        return self.finalize(
            prepared,
            resp.text,
            llm_ms,
            resp.prompt_tokens,
            resp.completion_tokens,
            resp.finish_reason,
        )

    # ---------- Streaming generation ----------
    def generate_stream(
        self,
        query: str,
        dense: FaissIndex,
        bm25: BM25Retriever,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[Tuple[str, Union[str, GenerationResult]]]:
        prepared = self.prepare(query, dense, bm25, history)

        prompt_tokens = sum(
            self.llm.count_tokens(m.get("content", "")) for m in prepared.messages
        )

        t_llm = time.perf_counter()
        parts: List[str] = []
        n_chunks = 0

        for piece in self.llm.chat_stream(prepared.messages):
            parts.append(piece)
            n_chunks += 1
            yield ("token", piece)

        llm_ms = (time.perf_counter() - t_llm) * 1000
        answer = "".join(parts).strip()

        result = self.finalize(
            prepared,
            answer,
            llm_ms,
            prompt_tokens,
            n_chunks,
            "stop",
        )
        yield ("result", result)