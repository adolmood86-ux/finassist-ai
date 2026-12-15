"""
test_bm25.py
------------
Build BM25 directly from chunks.jsonl (in memory) and test EN/AR queries.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retrieval.bm25_retriever import BM25Retriever, tokenize  # noqa: E402


def load_chunks(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks")

    retriever = BM25Retriever()
    retriever.build(chunks)

    queries = [
        ("EN", "How much is the early settlement fee on a personal loan?"),
        ("EN", "What is the minimum opening deposit for Youth & Student Account 100 NVD?"),
        ("AR", "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟"),
        ("AR", "إنّ الحد الأدنى لفتح حساب الشباب والطلاب"),
    ]

    for label, query in queries:
        print("\n" + "=" * 70)
        print(f"[{label}] {query}")
        print("Tokens:", tokenize(query)[:12], "...")
        results = retriever.search(query, k=3)
        print("-" * 70)
        if not results:
            print("  (no matches)")
            continue
        for i, r in enumerate(results, 1):
            c = r["chunk"]
            print(f"  {i}. score={r['score']:.3f} | {r['chunk_id']} | lang={c['lang']}")
            print(f"     section: {c['section'][:75]}")

    print("\nBM25 OK")


if __name__ == "__main__":
    main()