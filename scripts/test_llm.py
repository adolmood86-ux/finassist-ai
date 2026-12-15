"""
test_llm.py
-----------
Benchmark the LLM wrapper across n_threads values and verify chat template.

Usage:
    python scripts/test_llm.py                  # default (n_threads from config)
    python scripts/test_llm.py 4                # test with n_threads=4
    python scripts/test_llm.py 4 6 8            # compare multiple values
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from generation.llm import LLM  # noqa: E402


TEST_SYSTEM = "You must answer EVERY question in French, regardless of the " \
              "user's language. Keep answers under 15 words."
TEST_USER = "What is the capital of France?"

TEST_AR_SYSTEM = "أنت مساعد مصرفي. أجب بإيجاز شديد بالعربية."
TEST_AR_USER = "ما هي عاصمة مصر؟"


def run_one(n_threads: int) -> None:
    print("=" * 70)
    print(f"n_threads = {n_threads}")
    print("=" * 70)

    llm = LLM(n_threads=n_threads)
    print(f"Loaded: n_ctx={llm.n_ctx}, n_threads={llm.n_threads}\n")

    # --- Test 1: system prompt obedience (EN question -> FR answer) ---
    r = llm.generate(system=TEST_SYSTEM, user=TEST_USER, max_tokens=40)
    tps = (r.completion_tokens / (r.completion_ms / 1000)) if r.completion_ms > 0 else 0.0
    print(f"[1] System-prompt obedience (FR expected)")
    print(f"    Response : {r.text!r}")
    print(f"    Tokens   : prompt={r.prompt_tokens}  completion={r.completion_tokens}")
    print(f"    Timing   : prompt={r.prompt_ms:.0f}ms  completion={r.completion_ms:.0f}ms  total={r.total_ms:.0f}ms")
    print(f"    Speed    : {tps:.2f} tok/s (generation)\n")

    # --- Test 2: Arabic ---
    r2 = llm.generate(system=TEST_AR_SYSTEM, user=TEST_AR_USER, max_tokens=40)
    tps2 = (r2.completion_tokens / (r2.completion_ms / 1000)) if r2.completion_ms > 0 else 0.0
    print(f"[2] Arabic generation")
    print(f"    Response : {r2.text!r}")
    print(f"    Tokens   : prompt={r2.prompt_tokens}  completion={r2.completion_tokens}")
    print(f"    Timing   : prompt={r2.prompt_ms:.0f}ms  completion={r2.completion_ms:.0f}ms  total={r2.total_ms:.0f}ms")
    print(f"    Speed    : {tps2:.2f} tok/s (generation)\n")

    # Summary
    print(f"SUMMARY n_threads={n_threads}: total_test1={r.total_ms:.0f}ms  total_test2={r2.total_ms:.0f}ms\n")


def main() -> None:
    if len(sys.argv) > 1:
        thread_values = [int(x) for x in sys.argv[1:]]
    else:
        thread_values = [None]  # use config default

    for tv in thread_values:
        if tv is None:
            run_one(n_threads=None)  # type: ignore[arg-type]
        else:
            run_one(n_threads=tv)

    print("LLM benchmark done.")


if __name__ == "__main__":
    main()