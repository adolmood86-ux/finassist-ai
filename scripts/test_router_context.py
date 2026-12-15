"""
test_router_context.py
----------------------
End-to-end retrieval pipeline (no LLM yet):
    Router -> Hybrid Retrieval -> Reranker -> Context Builder
Prints the final formatted context and source list for several queries.
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder                  # noqa: E402
from indexing.faiss_index import FaissIndex               # noqa: E402
from retrieval.bm25_retriever import BM25Retriever        # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever    # noqa: E402
from retrieval.reranker import Reranker                   # noqa: E402
from generation.router import QueryRouter                 # noqa: E402
from generation.context_builder import ContextBuilder     # noqa: E402


QUERIES = [
    "What is the minimum opening deposit for Youth & Student Account?",
    "Compare Smart Saver and Horizon Premium accounts",
    "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟",
    "What is the weather today?",
]


def main() -> None:
    embedder = Embedder()
    dense = FaissIndex.load(PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim)
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")
    hybrid = HybridRetriever(embedder, dense, bm25)
    reranker = Reranker()
    router = QueryRouter()
    builder = ContextBuilder()

    for q in QUERIES:
        print("=" * 70)
        print(f"Query: {q}")

        t0 = time.perf_counter()
        decision = router.route(q)
        print(f"Route : lang={decision.language} intent={decision.intent} "
              f"top_k={decision.top_k} cand_k={decision.candidate_k} "
              f"multi_doc={decision.multi_doc} retrieve={decision.needs_retrieval}")

        if not decision.needs_retrieval:
            print("No retrieval needed (greeting / out_of_scope).")
            print(f"Total latency: {(time.perf_counter() - t0) * 1000:.0f} ms")
            continue

        candidates = hybrid.search(q, k=decision.candidate_k)
        reranked = reranker.rerank(q, candidates, top_k=decision.top_k)
        ctx = builder.build(decision, reranked)
        ms = (time.perf_counter() - t0) * 1000

        print(f"Built context: {ctx.num_chunks} chunks, {ctx.total_chars} chars, "
              f"dropped_by_score={ctx.dropped_by_score}, latency={ms:.0f} ms")
        print("Sources:")
        for s in ctx.sources:
            print(f"  [{s['tag']}] {s['chunk_id']} | lang={s['lang']} | score={s['score']:.3f}")
        print("-" * 70)
        print(ctx.formatted[:900] + ("..." if len(ctx.formatted) > 900 else ""))

    print("\nRouter + ContextBuilder OK")


if __name__ == "__main__":
    main()