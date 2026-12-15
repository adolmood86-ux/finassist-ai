"""
test_loader.py
--------------
Verify that the loader correctly splits the knowledge base
into 10 English + 10 Arabic documents.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.loader import load_all  # noqa: E402


def main() -> None:
    raw_dir = PROJECT_ROOT / "data" / "raw"
    docs = load_all(raw_dir)

    en_count = sum(1 for d in docs if d.lang == "en")
    ar_count = sum(1 for d in docs if d.lang == "ar")

    print(f"Total docs : {len(docs)}")
    print(f"EN         : {en_count}")
    print(f"AR         : {ar_count}")
    print("-" * 60)

    for d in docs:
        preview = d.title[:55] if d.title else "(no title)"
        print(f"{d.doc_id:<11} | {d.lang} | {len(d.content):>5} chars | {d.source_file:<26} | {preview}")

    # Sanity checks
    assert len(docs) == 20, f"Expected 20 docs, got {len(docs)}"
    assert en_count == 10 and ar_count == 10, "Expected 10 EN + 10 AR"
    assert all(d.content for d in docs), "Some document has empty content"
    print("-" * 60)
    print("Loader OK")


if __name__ == "__main__":
    main()