"""
streamlit_app.py
----------------
FinAssist AI — Streamlit chat interface with token streaming.

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import streamlit as st

# ------------------------------------------------------------------
# Path setup (must run BEFORE any ML import — config sets offline env)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = PROJECT_ROOT / "app"
for p in (str(SRC_DIR), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402

from generation.generator import Generator            # noqa: E402
from indexing.embeddings import Embedder              # noqa: E402
from indexing.faiss_index import FaissIndex           # noqa: E402
from memory.conversation import ConversationMemory    # noqa: E402
from retrieval.bm25_retriever import BM25Retriever    # noqa: E402
from styles import detect_direction, inject_global_css, render_message  # noqa: E402


st.set_page_config(
    page_title="FinAssist AI",
    page_icon="🏦",
    layout="centered",
    initial_sidebar_state="expanded",
)


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


@st.cache_resource(show_spinner="Loading FinAssist AI models (one-time, ~15s)...")
def load_pipeline():
    embedder = Embedder()
    dense = FaissIndex.load(
        PROJECT_ROOT / "data" / "processed" / "faiss_index", embedder.dim
    )
    bm25 = BM25Retriever.load(PROJECT_ROOT / "data" / "processed" / "bm25_index")
    gen = Generator(embedder=embedder, dense=dense, bm25=bm25)
    return embedder, dense, bm25, gen


def _ensure_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory(max_turns=6)


def render_sidebar() -> None:
    with st.sidebar:
        st.header("FinAssist AI")
        st.caption("Advanced Local Bilingual RAG")
        st.markdown("---")
        st.markdown("**Pipeline**")
        st.markdown(
            "- Hybrid Retrieval (FAISS + BM25)\n"
            "- Reciprocal Rank Fusion\n"
            "- Cross-Encoder Rerank\n"
            "- Qwen2.5-3B-Instruct (local)\n"
            "- Grounded answers with citations"
        )
        st.markdown("---")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.memory = ConversationMemory(max_turns=6)
            st.rerun()
        st.markdown("---")
        st.caption("All data is fictional. Offline local inference.")


def display_sources(sources: List[Dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for s in sources:
            st.markdown(
                f"**[{s['tag']}]** `{s['chunk_id']}` · "
                f"doc=`{s['doc_id']}` · lang=`{s['lang']}` · "
                f"score=`{s['score']:.2f}`"
            )
            if s.get("section"):
                st.caption(s["section"])


def render_history() -> None:
    for msg in st.session_state.messages:
        role = msg["role"]
        render_message(msg["content"], role=role, citations=msg.get("citations"))
        if role == "assistant":
            display_sources(msg.get("sources", []))
            meta = msg.get("meta")
            if meta:
                st.caption(meta)


def handle_query(query: str, dense, bm25, gen) -> None:
    # 1) Show user message immediately
    st.session_state.messages.append({"role": "user", "content": query})
    render_message(query, role="user")

    history = st.session_state.memory.to_messages()
    q_dir = detect_direction(query)

    # 2) Placeholder for streaming answer
    placeholder = st.empty()
    placeholder.html(
        '<div class="finassist-msg finassist-assistant" dir="ltr">⏳ Retrieving context…</div>'
    )

    accumulated = ""
    result = None

    for kind, payload in gen.generate_stream(
        query, dense=dense, bm25=bm25, history=history
    ):
        if kind == "token":
            accumulated += payload
            placeholder.html(
                f'<div class="finassist-msg finassist-assistant" dir="{q_dir}">'
                f'{_esc(accumulated)}</div>'
            )
        elif kind == "result":
            result = payload

    if result is None:
        st.error("Generation failed: no result returned.")
        return

    # 3) Citations row directly under the streamed bubble
    if result.citations:
        tags = "".join(
            f'<span class="finassist-source-tag">{_esc(c)}</span>'
            for c in result.citations
        )
        st.html(f'<div class="finassist-sources" dir="ltr">Citations: {tags}</div>')

    display_sources(result.sources)

    meta = (
        f"⚡ {result.timing_ms.get('total_ms', 0):.0f} ms · "
        f"prompt={result.llm_stats.get('prompt_tokens', 0)} tok · "
        f"completion={result.llm_stats.get('completion_tokens', 0)} tok"
    )
    st.caption(meta)

    # 4) Persist to memory + history
    st.session_state.memory.add_turn(query, result.answer, result.sources)
    st.session_state.messages.append({
        "role": "assistant",
        "content": result.answer,
        "citations": result.citations,
        "sources": result.sources,
        "meta": meta,
    })


def main() -> None:
    inject_global_css()
    _ensure_state()
    render_sidebar()

    st.title("🏦 FinAssist AI")
    st.caption(
        "Ask about FinNova Bank accounts, cards, loans, fees, or policies. "
        "English and Arabic are supported."
    )

    if not st.session_state.messages:
        with st.expander("Example questions", expanded=True):
            st.markdown(
                "- What is the minimum opening deposit for a Youth & Student Account?\n"
                "- كم تبلغ رسوم السحب من صراف بنك محلي آخر؟\n"
                "- Compare Smart Saver and Horizon Premium accounts\n"
                "- How much is the early settlement fee on a personal loan?"
            )

    render_history()

    query = st.chat_input("Ask a question...")
    if query:
        _, dense, bm25, gen = load_pipeline()
        handle_query(query, dense, bm25, gen)


if __name__ == "__main__":
    main()