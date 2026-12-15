"""
smoke_test.py
-------------
Verify that all three local models load and run offline.
Run from project root:  python scripts/smoke_test.py
"""
import sys
import time
from pathlib import Path

# Make src/ importable so we can import config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402  (import after offline env is set)


# ==================== LLM ====================
def test_llm() -> None:
    from llama_cpp import Llama

    path = config.get_llm_path()
    print(f"\n[LLM] Loading: {path}")
    t0 = time.perf_counter()

    llm = Llama(
        model_path=path,
        n_ctx=config.LLM_N_CTX,
        n_threads=config.LLM_N_THREADS,
        n_gpu_layers=config.LLM_N_GPU_LAYERS,
        verbose=False,
    )

    load_time = time.perf_counter() - t0
    print(f"      Loaded in {load_time:.1f}s")

    prompt = "Reply with exactly one word: hello"
    t1 = time.perf_counter()
    out = llm(
        prompt,
        max_tokens=16,
        temperature=0.0,
    )
    gen_time = time.perf_counter() - t1

    text = out["choices"][0]["text"].strip()
    tokens = out["usage"]["completion_tokens"]
    tps = tokens / gen_time if gen_time > 0 else 0.0

    print(f"      Reply: {text!r}")
    print(f"      Generated {tokens} tokens in {gen_time:.2f}s ({tps:.1f} tok/s)")

    assert text, "LLM returned empty response"
    print("      OK")


# ==================== Embeddings ====================
def test_embeddings() -> None:
    from sentence_transformers import SentenceTransformer

    path = config.get_embeddings_path()
    print(f"\n[EMB] Loading: {path}")
    t0 = time.perf_counter()

    model = SentenceTransformer(path, device="cpu")

    load_time = time.perf_counter() - t0
    print(f"      Loaded in {load_time:.1f}s")

    texts = [
        config.E5_QUERY_PREFIX + "What is the minimum deposit?",
        config.E5_PASSAGE_PREFIX + "The minimum opening deposit is 500 NVD.",
        config.E5_QUERY_PREFIX + "ما هو الحد الأدنى للإيداع؟",
    ]

    t1 = time.perf_counter()
    vecs = model.encode(texts, normalize_embeddings=True)
    enc_time = time.perf_counter() - t1

    print(f"      Encoded {len(texts)} texts in {enc_time:.2f}s")
    print(f"      Shape: {vecs.shape}, dim expected: {config.EMBEDDING_DIM}")

    assert vecs.shape[0] == len(texts)
    assert vecs.shape[1] == config.EMBEDDING_DIM, (
        f"Expected dim {config.EMBEDDING_DIM}, got {vecs.shape[1]}"
    )

    # Sanity: EN query vs EN passage should be closer than EN query vs AR query
    sim_en_en = float(vecs[0] @ vecs[1])
    sim_en_ar = float(vecs[0] @ vecs[2])
    print(f"      sim(EN query, EN passage) = {sim_en_en:.3f}")
    print(f"      sim(EN query, AR query)   = {sim_en_ar:.3f}")
    print("      OK")


# ==================== Reranker ====================
def test_reranker() -> None:
    from sentence_transformers import CrossEncoder

    path = config.get_reranker_path()
    print(f"\n[RRK] Loading: {path}")
    t0 = time.perf_counter()

    model = CrossEncoder(path, device="cpu")

    load_time = time.perf_counter() - t0
    print(f"      Loaded in {load_time:.1f}s")

    query = "How many free withdrawals does the Smart Saver account get?"
    candidates = [
        "The Smart Saver account offers 4 free debit withdrawals per month.",
        "The Youth account is for students aged 16 to 25.",
        "FinNova Bank was founded in 2018.",
    ]

    t1 = time.perf_counter()
    scores = model.predict([(query, c) for c in candidates])
    rerank_time = time.perf_counter() - t1

    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    print(f"      Reranked {len(candidates)} candidates in {rerank_time:.2f}s")
    for idx in order:
        print(f"      score={scores[idx]:.3f}  -> {candidates[idx][:60]}...")

    assert order[0] == 0, "Reranker should rank the correct passage first"
    print("      OK")


# ==================== Main ====================
def main() -> None:
    print("=" * 60)
    print("FinAssist AI - Smoke Test (Offline)")
    print("=" * 60)

    test_llm()
    test_embeddings()
    test_reranker()

    print("\n" + "=" * 60)
    print("ALL MODELS OK - You are ready for Phase 1.")
    print("=" * 60)


if __name__ == "__main__":
    main()