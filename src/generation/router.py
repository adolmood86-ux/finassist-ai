"""
router.py
---------
Rule-based query router for FinAssist AI.

Now history-aware:
  - Follow-up queries (short or containing coreference cues) are never
    classified as out_of_scope when conversation history exists.
  - Expanded English/Arabic domain keyword coverage.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import config


_AR_RANGE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RANGE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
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

# Coreference / follow-up cues (signals that the query refers to earlier context)
_FOLLOWUP_CUES = [
    r"\b(it|its|they|them|this|that|these|those|same|one|ones|on\s+it|for\s+it|of\s+it|with\s+it)\b",
    r"(عليها|عليه|فيه|فيها|لها|له|به|بها|منه|منها|ذلك|تلك|هذه|هذا|نفسها|نفسه|إعفاؤها|اعفاؤها)",
]

# Expanded bilingual domain keywords
_DOMAIN_KEYWORDS = [
    # English
    "account", "accounts", "bank", "loan", "loans", "mortgage", "mortgages",
    "card", "cards", "credit", "debit", "deposit", "deposits", "withdraw",
    "withdrawal", "withdrawals", "transfer", "transfers", "fee", "fees",
    "waive", "waiver", "waived", "foreign", "transaction", "transactions",
    "interest", "rate", "rates", "limit", "limits", "kyc", "atm", "swift",
    "savings", "current", "premium", "youth", "student", "statement",
    "pin", "otp", "beneficiary", "dormant", "closure", "penalty", "apr",
    "ltv", "dti", "annual", "monthly", "daily", "holder", "holders",
    "customer", "customers", "client", "clients", "tier", "tiers",
    "eligibility", "eligible", "salary", "balance", "grace", "period",
    "settlement", "early", "processing", "cash", "advance", "advances",
    "reward", "rewards", "cashback", "eligibility",
    # Arabic
    "حساب", "حسابات", "بنك", "قرض", "قروض", "تمويل", "تمويلات", "بطاقة",
    "بطاقات", "ائتمان", "ائتمانية", "خصم", "إيداع", "ايداع", "سحب",
    "تحويل", "تحويلات", "رسوم", "رسوم", "فائدة", "فوائد", "حد", "حدود",
    "صراف", "توفير", "جاري", "مميز", "شباب", "طلاب", "كشف", "عقاري",
    "عقارية", "غرامة", "رصيد", "عميل", "عملاء", "فئة", "فئات", "إعفاء",
    "اعفاء", "إعفاؤها", "اعفاؤها", "راتب", "رواتب", "سنوي", "سنوية",
    "شهري", "شهرية", "معاملة", "معاملات", "دولي", "دولية", "محلي",
    "محلية", "سداد", "مبكر", "معالجة", "سحب", "نقدي", "مكافآت",
    "استرداد", "فترة", "سماح", "أهلية", "شروط", "متطلبات",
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
        self._followup_re = [re.compile(p, re.IGNORECASE) for p in _FOLLOWUP_CUES]

    @staticmethod
    def _has_any(patterns, text: str) -> bool:
        return any(p.search(text) for p in patterns)

    @staticmethod
    def _has_domain_keyword(text: str) -> bool:
        low = text.lower()
        return any(k in low for k in _DOMAIN_KEYWORDS)

    def route(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> RouteDecision:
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

        # 2) Out of scope check (history-aware)
        has_oos = self._has_any(self._oos_re, q)
        has_domain = self._has_domain_keyword(q)
        is_followup = bool(history) and (
            self._has_any(self._followup_re, q) or len(q.split()) <= 8
        )

        if has_oos or (not has_domain and not is_followup):
            return RouteDecision(
                language=lang,
                intent="out_of_scope",
                top_k=0,
                candidate_k=0,
                multi_doc=False,
                min_rerank_score=0.0,
                needs_retrieval=False,
                reason="no FinNova domain keyword and not a follow-up",
            )

        # 3) Comparison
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

        # 4) Numeric / factual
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

        # 5) Default general
        return RouteDecision(
            language=lang,
            intent="general",
            top_k=config.RETRIEVAL_TOP_K,
            candidate_k=config.RETRIEVAL_CANDIDATE_K,
            multi_doc=False,
            min_rerank_score=config.MIN_RERANK_SCORE,
            needs_retrieval=True,
            reason="domain keyword or follow-up detected",
        )