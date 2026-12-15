"""
test_prompt_builder.py
----------------------
Verify that PromptBuilder produces the right message structure
for every intent (grounded / greeting / out_of_scope) in EN and AR.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from generation.router import QueryRouter                      # noqa: E402
from generation.context_builder import BuiltContext, ContextBuilder  # noqa: E402
from generation.prompt_builder import PromptBuilder            # noqa: E402


def make_fake_context() -> BuiltContext:
    return BuiltContext(
        formatted="[S1] doc=FNV-KB-009 | lang=en | section=Q03\nA03: 100 NVD.",
        sources=[{"tag": "S1", "chunk_id": "FNV-KB-009-en-002", "doc_id": "FNV-KB-009",
                  "lang": "en", "section": "Q03", "score": 10.3}],
        num_chunks=1,
        total_chars=50,
        dropped_by_score=0,
    )


def show(label: str, messages):
    print("=" * 70)
    print(f"CASE: {label}")
    print("-" * 70)
    for m in messages:
        content = m["content"]
        preview = content if len(content) < 400 else content[:400] + "..."
        print(f"[{m['role'].upper()}]\n{preview}\n")


def main() -> None:
    router = QueryRouter()
    builder = PromptBuilder()

    cases = [
        ("general EN", "What is the minimum deposit for Youth & Student Account?"),
        ("general AR", "ما هو الحد الأدنى لفتح حساب الشباب والطلاب؟"),
        ("greeting EN", "hi"),
        ("greeting AR", "مرحبا"),
        ("out_of_scope EN", "What is the weather today?"),
        ("out_of_scope AR", "ما هو الطقس اليوم؟"),
    ]

    for label, q in cases:
        d = router.route(q)
        ctx = make_fake_context() if d.needs_retrieval else None
        msgs = builder.build(d, q, ctx)
        show(f"{label} (intent={d.intent}, lang={d.language})", msgs)

    print("PromptBuilder OK")


if __name__ == "__main__":
    main()