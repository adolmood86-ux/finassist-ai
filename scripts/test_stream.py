"""
test_stream.py
--------------
Verify streaming end-to-end and measure Time-To-First-Token (TTFT).
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from indexing.embeddings import Embedder
from indexing.faiss_index import FaissIndex
from retrieval.bm25_retriever import BM25Retriever
from generation.generator import Generator


def main():
    embedder = Embedder()
    dense = FaissIndex.load(PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim)
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")
    gen = Generator(embedder=embedder, dense=dense, bm25=bm25)

    query = "What is the minimum opening deposit for Youth & Student Account?"
    print(f"QUERY: {query}\n")

    t0 = time.perf_counter()
    ttft = None
    result = None

    for kind, payload in gen.generate_stream(query, dense=dense, bm25=bm25):
        if kind == "token":
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
                print(f"[TTFT: {ttft:.0f} ms]\n")
            print(payload, end="", flush=True)
        elif kind == "result":
            result = payload

    print("\n")
    print("-" * 60)
    print(f"Total time : {result.timing_ms['total_ms']:.0f} ms")
    print(f"LLM time   : {result.timing_ms['llm_ms']:.0f} ms")
    print(f"TTFT       : {ttft:.0f} ms" if ttft else "TTFT       : n/a")
    print(f"Citations  : {result.citations}")
    print(f"Invalid    : {result.invalid_citations}")
    print("Streaming OK")


if __name__ == "__main__":
    main()