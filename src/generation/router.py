"""
router.py
---------
Rule-based query router for FinAssist AI.

Responsibilities:
  - Detect query language (en / ar / mixed).
  - Classify query intent into a small set of categories.
  - Return retrieval settings tailored to that intent.

Design notes:
  - Pure heuristics (regex + token counts) so classification is fast,
    deterministic, and free (no LLM call).
  - Categories are intentionally coarse; the goal is to shape retrieval
    and prompt behaviour, not to replace the LLM.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict

import config


# ---------- Language detection ----------
_AR_RANGE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RANGE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Return 'en', 'ar', or 'mixed' based on character composition."""
    ar_chars = len(_AR_RANGE.findall(text))
    en_chars = len(_LATIN_RANGE.findall(text))
    total = ar_chars + en_chars
    if total == 0:
        return "en"
    ar_ratio = ar_chars / total
    if ar_ratio >= 0.7:
        return "ar"
    if ar_ratio <= 0.3:
        return "en"
    return "mixed"


# ---------- Intent patterns ----------
_GREETING_PATTERNS = [
    r"^\s*(hi|hello|hey|greetings|good\s+(morning|evening|afternoon))\b",
    r"^\s*(مرحبا|أهلا|اهلا|السلام عليكم|صباح الخير|مساء الخير)\b",
]

_COMPARISON_PATTERNS = [
    r"\b(compare|comparison|vs\.?|versus|difference|differences|which\s+is\s+better|better\s+than)\b",
    r"(قارن|مقارنة|الفرق\s+بين|ما\s+الفرق|ايه\s+الفرق|أيهما\s+أفضل|افضل\s+من)",
]

_NUMERIC_PATTERNS = [
    r"\b(how\s+(much|many)|what\s+is\s+the\s+(fee|rate|interest|percentage|penalty|limit)|percentage|fee|rate|amount|cost)\b",
    r"(كم|ما\s+هي\s+النسبة|ما\s+هو\s+الحد|رسوم|غرامة|نسبة|فائدة|مبلغ|تكلفة)",
]

_OUT_OF_SCOPE_PATTERNS = [
    r"\b(weather|stock\s+market|recipe|football|movie|song|poem|joke|translate)\b",
    r"(الطقس|البورصة|وصفة|كورة|فيلم|أغنية|قصيدة|نكتة|ترجم)",
]

# Domain keywords: if none are present, boost the chance of out_of_scope
_DOMAIN_KEYWORDS = [
    "account", "bank", "loan", "mortgage", "card", "deposit", "withdraw",
    "transfer", "fee", "interest", "rate", "limit", "kyc", "atm", "swift",
    "savings", "current", "premium", "youth", "student", "statement", "pin",
    "otp", "beneficiary", "dormant", "closure", "penalty", "apr", "ltv", "dti",
    "حساب", "بنك", "قرض", "تمويل", "بطاقة", "إيداع", "سحب", "تحويل", "رسوم",
    "فائدة", "حد", "صراف", "توفير", "جاري", "مميز", "شباب", "طلاب", "كشف",
    "قرض", "عقاري", "غرامة", "رصيد",
]


@dataclass
class RouteDecision:
    language: str
    intent: str
    top_k: int
    candidate_k: int
    multi_doc: bool
    min_rerank_score: float
    needs_retrieval: bool
    reason: str

    def to_dict(self) -> Dict:
        return asdict(self)


class QueryRouter:
    """Rule-based router that picks retrieval settings per query."""

    def __init__(self) -> None:
        self._greeting_re = [re.compile(p, re.IGNORECASE) for p in _GREETING_PATTERNS]
        self._comparison_re = [re.compile(p, re.IGNORECASE) for p in _COMPARISON_PATTERNS]
        self._numeric_re = [re.compile(p, re.IGNORECASE) for p in _NUMERIC_PATTERNS]
        self._oos_re = [re.compile(p, re.IGNORECASE) for p in _OUT_OF_SCOPE_PATTERNS]

    # ---------- Helpers ----------
    @staticmethod
    def _has_any(patterns, text: str) -> bool:
        return any(p.search(text) for p in patterns)

    @staticmethod
    def _has_domain_keyword(text: str) -> bool:
        low = text.lower()
        return any(k in low for k in _DOMAIN_KEYWORDS)

    # ---------- Public API ----------
    def route(self, query: str) -> RouteDecision:
        q = query.strip()
        lang = detect_language(q)

        # 1) Greeting (no retrieval needed)
        if self._has_any(self._greeting_re, q) and len(q.split()) <= 4:
            return RouteDecision(
                language=lang,
                intent="greeting",
                top_k=0,
                candidate_k=0,
                multi_doc=False,
                min_rerank_score=0.0,
                needs_retrieval=False,
                reason="short greeting detected",
            )

        # 2) Out of scope
        if self._has_any(self._oos_re, q) or not self._has_domain_keyword(q):
            return RouteDecision(
                language=lang,
                intent="out_of_scope",
                top_k=0,
                candidate_k=0,
                multi_doc=False,
                min_rerank_score=0.0,
                needs_retrieval=False,
                reason="no FinNova domain keyword detected",
            )

        # 3) Comparison (needs wider retrieval, multi-doc)
        if self._has_any(self._comparison_re, q):
            return RouteDecision(
                language=lang,
                intent="comparison",
                top_k=config.RETRIEVAL_TOP_K_COMPARISON,
                candidate_k=config.RETRIEVAL_CANDIDATE_K_COMPARISON,
                multi_doc=True,
                min_rerank_score=config.MIN_RERANK_SCORE,
                needs_retrieval=True,
                reason="comparison keywords detected",
            )

        # 4) Numeric / factual (keep the default, slightly wider candidate pool)
        if self._has_any(self._numeric_re, q):
            return RouteDecision(
                language=lang,
                intent="numeric",
                top_k=config.RETRIEVAL_TOP_K,
                candidate_k=config.RETRIEVAL_CANDIDATE_K,
                multi_doc=False,
                min_rerank_score=config.MIN_RERANK_SCORE,
                needs_retrieval=True,
                reason="numeric/factual keywords detected",
            )

        # 5) Default general question
        return RouteDecision(
            language=lang,
            intent="general",
            top_k=config.RETRIEVAL_TOP_K,
            candidate_k=config.RETRIEVAL_CANDIDATE_K,
            multi_doc=False,
            min_rerank_score=config.MIN_RERANK_SCORE,
            needs_retrieval=True,
            reason="domain keyword present, default settings",
        )