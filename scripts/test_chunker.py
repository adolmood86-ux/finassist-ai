"""
test_chunker.py
---------------
Run the full ingestion pipeline (load -> clean -> chunk) and inspect the result.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.loader import load_all          # noqa: E402
from processing.cleaner import clean_text      # noqa: E402
from processing.chunker import chunk_all       # noqa: E402


def main() -> None:
    docs = load_all(PROJECT_ROOT / "data" / "raw")
    for d in docs:
        d.content = clean_text(d.content)

    chunks = chunk_all(docs)

    print(f"Total chunks : {len(chunks)}")
    print(f"EN           : {sum(1 for c in chunks if c.lang == 'en')}")
    print(f"AR           : {sum(1 for c in chunks if c.lang == 'ar')}")

    sizes = [len(c.content) for c in chunks]
    print(f"Avg size     : {sum(sizes) / len(sizes):.0f} chars")
    print(f"Min / Max    : {min(sizes)} / {max(sizes)}")
    print("-" * 60)
    print("Sample chunks:")
    for c in chunks[:4]:
        print(f"\n[{c.chunk_id}] lang={c.lang} chars={len(c.content)}")
        print(f"section: {c.section}")
        print(c.content[:200].replace("\n", " ⏎ ") + "...")

    out = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()