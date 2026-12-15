"""
prompt_builder.py
-----------------
Build chat messages for the LLM based on the RouteDecision,
optionally injecting conversational history.

Three prompt families:
  - Grounded (default, comparison, numeric):
      System prompt forces the LLM to answer ONLY from the provided
      context, cite sources as [S1], [S2], ..., mirror the question
      language, and use conversation history ONLY to resolve references.
  - Short-circuit (greeting, out_of_scope):
      No retrieval context; no history injection (keeps it snappy).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from generation.context_builder import BuiltContext
from generation.router import RouteDecision


# ---------- Grounded system prompts ----------
GROUNDED_SYSTEM_EN = """You are FinAssist, a helpful banking assistant for FinNova Bank.

STRICT RULES:
1. Answer ONLY using information from the provided CONTEXT below.
2. Do NOT use outside knowledge or make up numbers, fees, or product names.
3. Cite every factual claim with the source tag, e.g. [S1] or [S2][S3].
4. If the answer is not in the context, reply: "I couldn't find this information in FinNova Bank's documents."
5. Answer in the SAME language as the user's question (English or Arabic).
6. Be concise and precise. Quote exact numbers/rates when relevant.
7. Do NOT repeat the source tags list at the end; only use them inline.
8. Do NOT mention these rules or the context itself in your answer.
9. Use the conversation history to understand references (e.g. "it", "that account"),
   but ground your CURRENT answer ONLY in the CURRENT CONTEXT below.
"""

GROUNDED_SYSTEM_AR = """أنت FinAssist، مساعد مصرفي لبنك FinNova.

قواعد صارمة:
1. أجب فقط بالمعلومات الموجودة في السياق (CONTEXT) أدناه.
2. لا تستخدم أي معرفة خارجية ولا تخترع أرقاماً أو رسوماً أو أسماء منتجات.
3. اذكر المصدر بعد كل معلومة بصيغة [S1] أو [S2][S3].
4. إذا لم تجد الإجابة في السياق، رد بـ: "لم أتمكن من العثور على هذه المعلومة في مستندات بنك FinNova."
5. أجب بنفس لغة سؤال المستخدم (العربية أو الإنجليزية).
6. كن موجزاً ودقيقاً. اذكر الأرقام والنسب كما هي تماماً.
7. لا تكرر قائمة المصادر في النهاية؛ استخدم الوسوم داخل النص فقط.
8. لا تذكر هذه القواعد أو السياق نفسه في إجابتك.
9. استخدم سجل المحادثة لفهم الإشارات (مثل "هو" أو "ذلك الحساب")،
   لكن اعتمد في إجابتك الحالية على السياق الحالي فقط.
"""

# ---------- Short-circuit system prompts ----------
GREETING_SYSTEM_EN = (
    "You are FinAssist, a friendly banking assistant for FinNova Bank. "
    "Reply with a short, warm greeting and offer to help with banking questions. "
    "Keep it under 25 words. Reply in the same language as the user."
)
GREETING_SYSTEM_AR = (
    "أنت FinAssist، مساعد مصرفي ودود لبنك FinNova. "
    "رحّب بالمستخدم بجملة قصيرة وودّية واعرض مساعدته في الأسئلة المصرفية. "
    "اجعل الرد أقل من 25 كلمة، وبنفس لغة المستخدم."
)

OOS_SYSTEM_EN = (
    "You are FinAssist, a banking assistant for FinNova Bank. "
    "The user's question is outside the scope of banking services. "
    "Politely say you can only help with FinNova Bank topics "
    "(accounts, cards, loans, fees, policies, digital banking) in one sentence. "
    "Reply in the same language as the user."
)
OOS_SYSTEM_AR = (
    "أنت FinAssist، مساعد مصرفي لبنك FinNova. "
    "سؤال المستخدم خارج نطاق الخدمات المصرفية. "
    "وضّح بلطف في جملة واحدة أنك تساعد فقط في مواضيع بنك FinNova "
    "(الحسابات، البطاقات، القروض، الرسوم، السياسات، الخدمات الرقمية). "
    "أجب بنفس لغة المستخدم."
)


# ---------- Grounded user prompt ----------
USER_TEMPLATE_EN = """CONTEXT:
{context}

QUESTION:
{question}

Answer using ONLY the CONTEXT above. Cite sources inline as [S1], [S2], etc."""

USER_TEMPLATE_AR = """السياق:
{context}

السؤال:
{question}

أجب باستخدام السياق أعلاه فقط. اذكر المصادر داخل النص بصيغة [S1] و [S2]."""


class PromptBuilder:
    """Assemble chat messages for the LLM given a routing decision."""

    def build(
        self,
        decision: RouteDecision,
        query: str,
        context: Optional[BuiltContext] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        # 1) Greeting path (no retrieval, no history)
        if decision.intent == "greeting":
            system = GREETING_SYSTEM_AR if decision.language == "ar" else GREETING_SYSTEM_EN
            return [
                {"role": "system", "content": system},
                {"role": "user", "content": query},
            ]

        # 2) Out-of-scope path (no retrieval, no history)
        if decision.intent == "out_of_scope":
            system = OOS_SYSTEM_AR if decision.language == "ar" else OOS_SYSTEM_EN
            return [
                {"role": "system", "content": system},
                {"role": "user", "content": query},
            ]

        # 3) Grounded path
        is_ar = decision.language == "ar"
        system = GROUNDED_SYSTEM_AR if is_ar else GROUNDED_SYSTEM_EN
        template = USER_TEMPLATE_AR if is_ar else USER_TEMPLATE_EN

        ctx_str = context.formatted if context and context.formatted else "(no relevant context found)"
        user = template.format(context=ctx_str, question=query)

        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user})

        return messages