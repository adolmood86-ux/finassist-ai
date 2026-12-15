# FinAssist AI

A local, offline, bilingual (English/Arabic) RAG assistant for FinNova Bank (fictional banking dataset).

All data, fees, and products are fictional and created for educational/portfolio purposes.

## Features (Implemented)

- Bilingual ingestion (10 EN + 10 AR documents split from raw KB).
- Table-aware text cleaning and Arabic normalization (`إ/أ/آ -> ا`, `ة -> ه`, removing diacritics).
- Hierarchical chunking (145 chunks, section/FAQ-aware).
- Dense retrieval: `intfloat/multilingual-e5-small` + FAISS (`IndexFlatIP`).
- Lexical retrieval: BM25 (`rank_bm25`) with bilingual tokenization.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking (`mmarco-mMiniLMv2-L12-H384-v1`) with metadata-based dedup.
- Rule-based query router (language detection, intent classification: greeting, out-of-scope, comparison, numeric, general).
- Heuristic query expansion for follow-up questions using conversation history.
- Grounded generation using `Qwen2.5-3B-Instruct` (Q4_K_M GGUF) via `llama-cpp-python` with ChatML templates and streaming.
- Inline source citations (`[S1]`, `[S2]`) with validation of invalid/hallucinated tags.
- Bounded conversation memory (last N turns).
- Streamlit UI with auto RTL/LTR text direction for Arabic/English messages.

## Pipeline

1. Query → `QueryRouter`
2. Short-circuit on greeting / out-of-scope, or proceed to retrieval.
3. Query expansion using last user turn (if history exists).
4. Hybrid search: FAISS (dense) + BM25 (lexical) → RRF.
5. Cross-Encoder rerank + deduplicate by `(doc_id, chunk_index)`.
6. `ContextBuilder` drops negative-score chunks and enforces multi-doc diversity for comparison queries.
7. `PromptBuilder` applies strict grounding rules.
8. Local LLM streams answer with inline citations.
9. Citation validator flags any `[S#]` not present in retrieved context.

## Stack

- Python 3.13 (works on 3.11+)
- `llama-cpp-python` (CPU wheel)
- `sentence-transformers`
- `faiss-cpu`, `rank-bm25`
- `streamlit`
- No API keys, no cloud inference. Fully offline after first model download.

## Project Structure

├── app/
│ ├── streamlit_app.py
│ └── styles.py
├── data/
│ ├── raw/ # 10 bilingual KB files
│ ├── processed/ # generated chunks + FAISS + BM25 stores
│ └── eval/
├── models/ # downloaded locally (gitignored)
├── scripts/ # download, index, test scripts
└── src/
├── config.py
├── ingestion/loader.py
├── processing/{cleaner,chunker}.py
├── indexing/{embeddings,faiss_index}.py
├── retrieval/{bm25_retriever,hybrid_retriever,reranker}.py
├── generation/{router,context_builder,prompt_builder,llm,generator}.py
└── memory/conversation.py


## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   pip install --upgrade pip
   pip install -r requirements.txt

2. Install llama-cpp-python (CPU wheel for your platform).
   Example for Windows + Python 3.13:   
   pip install "https://huggingface.co/datasets/AIencoder/llama-cpp-wheels/resolve/main/windows/x86_64/cpu/0.3.36/llama_cpp_python-0.3.36-py3-none-win_amd64.whl"

3. Download models (~5 GB, one time):
   python scripts/download_models.py

4. Build indexes:
   python scripts/test_chunker.py
   python scripts/build_index.py
   python scripts/build_bm25.py   

5. Run the app:
   streamlit run app/streamlit_app.py   

Example Queries:
    What is the minimum opening deposit for a Youth & Student Account?

    كم تبلغ رسوم السحب من صراف بنك محلي آخر؟

    Compare Smart Saver and Horizon Premium accounts

    Follow-up: And what is its interest rate?   