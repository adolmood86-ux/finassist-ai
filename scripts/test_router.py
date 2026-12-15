"""
test_router.py
--------------
Sanity test for the QueryRouter across languages and intents.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from generation.router import QueryRouter  # noqa: E402


QUERIES = [
    "hi",
    "مرحبا",
    "What is the weather today?",
    "What is the minimum opening deposit for Youth & Student Account?",
    "Compare Smart Saver and Horizon Premium accounts",
    "قارن بين حساب التوفير الذكي وحساب هورايزون المميز",
    "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟",
    "How much is the early settlement fee?",
]


def main() -> None:
    router = QueryRouter()
    for q in QUERIES:
        d = router.route(q)
        print(f"\nQuery: {q}")
        print(f"  -> lang={d.language} intent={d.intent} "
              f"top_k={d.top_k} cand_k={d.candidate_k} "
              f"multi_doc={d.multi_doc} needs_retrieval={d.needs_retrieval}")
        print(f"  reason: {d.reason}")
    print("\nRouter OK")


if __name__ == "__main__":
    main()