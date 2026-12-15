"""
test_styles.py
--------------
Sanity check for direction detection (no Streamlit runtime needed).
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from styles import detect_direction  # noqa: E402


CASES = [
    ("What is the minimum deposit?", "ltr"),
    ("ما هو الحد الأدنى للإيداع؟", "rtl"),
    ("The Smart Saver Account offers 4 free withdrawals.", "ltr"),
    ("حساب التوفير الذكي يمنحك 4 عمليات سحب مجانية.", "rtl"),
    ("The account name is حساب التوفير الذكي", "rtl"),   # mixed, Arabic wins if >= latin
    ("12345", "ltr"),
    ("", "ltr"),
]


def main() -> None:
    for text, expected in CASES:
        got = detect_direction(text)
        mark = "OK" if got == expected else "FAIL"
        print(f"[{mark}] {got:>3} (expected {expected:>3}) | {text[:50]}")
        assert got == expected, f"Direction mismatch for: {text!r}"
    print("\nStyles OK")


if __name__ == "__main__":
    main()