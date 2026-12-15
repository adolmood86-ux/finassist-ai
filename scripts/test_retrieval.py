"""
test_retrieval.py
-----------------
Smoke test for dense retrieval using the saved FAISS index.

Runs bilingual queries (EN and AR) and prints top-k results with scores,
languages, sections, and retrieval latency.
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder     # noqa: E402
from indexing.faiss_index import FaissIndex  # noqa: E402


QUERIES = [
    ("EN", "What is the minimum opening deposit for a Youth & Student Account?"),
    ("EN", "How much is the early settlement fee on a personal loan?"),
    ("AR", "ما هو الحد الأدنى لفتح حساب الشباب والطلاب؟"),
    ("AR", "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟"),
]


def main() -> None:
    index_dir = PROJECT_ROOT / "data" / "processed" / "faiss_index"

    embedder = Embedder()
    index = FaissIndex.load(index_dir, dim=embedder.dim)
    print(f"Loaded index with {index.index.ntotal} vectors\n")

    for label, query in QUERIES:
        t0 = time.perf_counter()
        q_vec = embedder.embed_query(query)
        results = index.search(q_vec, k=5)
        latency_ms = (time.perf_counter() - t0) * 1000

        print("=" * 70)
        print(f"[{label}] {query}")
        print(f"Latency: {latency_ms:.1f} ms")
        print("-" * 70)
        for i, r in enumerate(results, 1):
            c = r["chunk"]
            snippet = c["content"].replace("\n", " ")[:90]
            print(f"  {i}. score={r['score']:.4f} | {r['chunk_id']} | lang={c['lang']}")
            print(f"     section: {c['section'][:70]}")
            print(f"     text   : {snippet}...")


if __name__ == "__main__":
    main()