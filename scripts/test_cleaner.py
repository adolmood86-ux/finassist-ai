"""
test_cleaner.py
---------------
Verify clean_text() and normalize_arabic() on real KB documents.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.loader import load_all          # noqa: E402
from processing.cleaner import clean_text, normalize_arabic  # noqa: E402


def main() -> None:
    docs = load_all(PROJECT_ROOT / "data" / "raw")

    # Pick one EN and one AR doc
    en = next(d for d in docs if d.doc_id == "FNV-KB-002" and d.lang == "en")
    ar = next(d for d in docs if d.doc_id == "FNV-KB-002" and d.lang == "ar")

    print("=" * 60)
    print("clean_text() on EN doc")
    print("=" * 60)
    cleaned_en = clean_text(en.content)
    print(f"before: {len(en.content)} chars -> after: {len(cleaned_en)} chars")
    print("-" * 60)
    print(cleaned_en[:600])
    print("-" * 60)

    print("\n" + "=" * 60)
    print("clean_text() on AR doc (table preservation check)")
    print("=" * 60)
    cleaned_ar = clean_text(ar.content)
    print(f"before: {len(ar.content)} chars -> after: {len(cleaned_ar)} chars")
    # print first table-like line found
    for line in cleaned_ar.split("\n"):
        if line.lstrip().startswith("|"):
            print("first table row:", line[:120])
            break
    print("-" * 60)

    print("\n" + "=" * 60)
    print("normalize_arabic()")
    print("=" * 60)
    samples = [
        "إنّ الحد الأدنى للإيداع هو 100 دينار نوفا",
        "الرصيد الأقصى للتحويل الأسبوعي",
        "رسومُ السحبِ الإضافي",
    ]
    for s in samples:
        print(f"  in : {s}")
        print(f"  out: {normalize_arabic(s)}")

    print("\nCleaner OK")


if __name__ == "__main__":
    main()