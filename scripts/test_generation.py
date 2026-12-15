"""
test_generation.py
------------------
End-to-end test of the full FinAssist RAG pipeline on bilingual queries:
    Router -> Hybrid -> Reranker -> Context -> Prompt -> LLM -> Answer + Citations

For each query, prints:
  - Routing decision
  - Answer text
  - Cited source tags
  - Any invalid citations
  - Per-stage latency breakdown
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder              # noqa: E402
from indexing.faiss_index import FaissIndex           # noqa: E402
from retrieval.bm25_retriever import BM25Retriever    # noqa: E402
from generation.generator import Generator            # noqa: E402


QUERIES = [
    "What is the minimum opening deposit for Youth & Student Account?",
    "كم تبلغ رسوم السحب من صراف بنك محلي آخر؟",
    "Compare Smart Saver and Horizon Premium accounts",
    "How much is the early settlement fee on a personal loan?",
    "What is the weather today?",
    "hi",
]


def main() -> None:
    embedder = Embedder()
    dense = FaissIndex.load(PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim)
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")

    print("Loading LLM and Reranker (this takes ~15s on CPU)...")
    gen = Generator(embedder=embedder, dense=dense, bm25=bm25)

    for q in QUERIES:
        print("\n" + "=" * 70)
        print(f"QUERY: {q}")

        result = gen.generate(q, dense=dense, bm25=bm25)

        print(f"ROUTE : intent={result.route['intent']} lang={result.route['language']} "
              f"retrieve={result.route['needs_retrieval']}")
        print("-" * 70)
        print(f"ANSWER:\n{result.answer}")
        print("-" * 70)
        print(f"Citations used   : {result.citations}")
        print(f"Invalid citations: {result.invalid_citations}")
        print(f"Refused          : {result.refused}")
        if result.sources:
            print("Sources in context:")
            for s in result.sources:
                print(f"  [{s['tag']}] {s['chunk_id']} (lang={s['lang']}, score={s['score']:.2f})")
        print(f"Timing (ms): " + " | ".join(
            f"{k}={v:.0f}" for k, v in result.timing_ms.items() if k != "total_ms"
        ) + f" | TOTAL={result.timing_ms['total_ms']:.0f}")
        print(f"LLM tokens: prompt={result.llm_stats['prompt_tokens']} "
              f"completion={result.llm_stats['completion_tokens']}")

    print("\nGeneration OK")


if __name__ == "__main__":
    main()