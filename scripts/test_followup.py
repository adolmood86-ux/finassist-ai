"""
test_followup.py
----------------
Verify that conversational history improves follow-up questions.

Scenario:
    Turn 1: "What is the minimum opening deposit for Youth & Student Account?"
    Turn 2: "And what is its interest rate?"   <- needs history to know "its"

Compares Turn 2 with and without history.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder              # noqa: E402
from indexing.faiss_index import FaissIndex           # noqa: E402
from retrieval.bm25_retriever import BM25Retriever    # noqa: E402
from generation.generator import Generator            # noqa: E402
from memory.conversation import ConversationMemory    # noqa: E402


def main() -> None:
    embedder = Embedder()
    dense = FaissIndex.load(PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim)
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")

    print("Loading LLM and Reranker...")
    gen = Generator(embedder=embedder, dense=dense, bm25=bm25)

    memory = ConversationMemory(max_turns=5)

    # ---- Turn 1 ----
    q1 = "What is the minimum opening deposit for Youth & Student Account?"
    r1 = gen.generate(q1, dense=dense, bm25=bm25)
    memory.add_turn(q1, r1.answer, r1.sources)

    print("=" * 70)
    print(f"TURN 1: {q1}")
    print("-" * 70)
    print(f"ANSWER:\n{r1.answer}")
    print(f"Citations: {r1.citations}")

    # ---- Turn 2 (follow-up) — WITHOUT history ----
    q2 = "And what is its interest rate?"
    r2_no_hist = gen.generate(q2, dense=dense, bm25=bm25, history=None)

    print("\n" + "=" * 70)
    print(f"TURN 2 (NO history): {q2}")
    print("-" * 70)
    print(f"ANSWER:\n{r2_no_hist.answer}")
    print(f"Sources in context: {[s['chunk_id'] for s in r2_no_hist.sources]}")

    # ---- Turn 2 (follow-up) — WITH history ----
    r2_hist = gen.generate(q2, dense=dense, bm25=bm25, history=memory.to_messages())

    print("\n" + "=" * 70)
    print(f"TURN 2 (WITH history): {q2}")
    print("-" * 70)
    print(f"ANSWER:\n{r2_hist.answer}")
    print(f"Sources in context: {[s['chunk_id'] for s in r2_hist.sources]}")
    print(f"Citations: {r2_hist.citations}")

    print("\nFollow-up OK")


if __name__ == "__main__":
    main()