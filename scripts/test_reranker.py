"""
test_reranker.py
----------------
End-to-end pipeline test: Hybrid (top-10) -> Reranker -> top-5.
Shows before/after ranking and measures reranker latency.
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder                 # noqa: E402
from indexing.faiss_index import FaissIndex              # noqa: E402
from retrieval.bm25_retriever import BM25Retriever       # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever   # noqa: E402
from retrieval.reranker import Reranker                  # noqa: E402


QUERIES = [
    ("EN", "How much is the early settlement fee on a personal loan?"),
    ("EN", "What is the minimum opening deposit for Youth & Student Account 100 NVD?"),
    ("AR", "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟"),
    ("AR", "إنّ الحد الأدنى لفتح حساب الشباب والطلاب"),
]


def show(results, top_n: int = 5):
    for i, r in enumerate(results[:top_n], 1):
        c = r["chunk"]
        print(f"      {i}. {r['chunk_id']} (score={r['score']:.4f}, lang={c['lang']})")


def main() -> None:
    embedder = Embedder()
    dense = FaissIndex.load(PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim)
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")
    hybrid = HybridRetriever(embedder, dense, bm25)
    reranker = Reranker()

    for label, query in QUERIES:
        print("=" * 70)
        print(f"[{label}] {query}")

        t0 = time.perf_counter()
        candidates = hybrid.search(query, k=10)
        hybrid_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        reranked = reranker.rerank(query, candidates, top_k=5)
        rerank_ms = (time.perf_counter() - t1) * 1000

        print(f"  Hybrid top-5 (latency {hybrid_ms:.0f} ms):")
        show(candidates, 5)
        print(f"  After Rerank + Dedup (latency {rerank_ms:.0f} ms):")
        show(reranked, 5)

    print("\nReranker OK")


if __name__ == "__main__":
    main()