"""
test_hybrid.py
--------------
Compare dense-only, BM25-only, and hybrid (RRF) retrieval on bilingual queries.

Note: hybrid RRF scores are small (e.g. ~0.016 per contributor at rank 1)
because RRF sums 1/(k+rank). Focus on ranking order, not absolute values.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder                 # noqa: E402
from indexing.faiss_index import FaissIndex              # noqa: E402
from retrieval.bm25_retriever import BM25Retriever       # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever   # noqa: E402


QUERIES = [
    ("EN", "How much is the early settlement fee on a personal loan?"),
    ("EN", "What is the minimum opening deposit for Youth & Student Account 100 NVD?"),
    ("AR", "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟"),
    ("AR", "إنّ الحد الأدنى لفتح حساب الشباب والطلاب"),
]


def show(results, top_n: int = 3):
    for i, r in enumerate(results[:top_n], 1):
        c = r["chunk"]
        print(f"      {i}. {r['chunk_id']} (score={r['score']:.4f}, lang={c['lang']})")


def main() -> None:
    embedder = Embedder()
    dense = FaissIndex.load(PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim)
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")
    hybrid = HybridRetriever(embedder, dense, bm25)

    for label, query in QUERIES:
        print("=" * 70)
        print(f"[{label}] {query}")

        print("  Dense-only:")
        show(dense.search(embedder.embed_query(query), k=5))

        print("  BM25-only:")
        show(bm25.search(query, k=5))

        print("  Hybrid (RRF):")
        show(hybrid.search(query, k=5))

    print("\nHybrid OK")


if __name__ == "__main__":
    main()