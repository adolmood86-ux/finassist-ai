"""
styles.py
---------
RTL/LTR handling and global CSS for the FinAssist Streamlit UI.

Provides:
  - detect_direction(text): 'rtl' if Arabic-dominant, else 'ltr'.
  - inject_global_css(): register global CSS once per session.
  - render_message(text, role): render a chat bubble with the correct
    text direction (works for mixed-language content).
"""
from __future__ import annotations

import re
from typing import Literal

import streamlit as st


# ---------- Direction detection ----------
_AR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_direction(text: str) -> Literal["rtl", "ltr"]:
    """Return 'rtl' when the text is Arabic-dominant, otherwise 'ltr'."""
    ar = len(_AR_RE.findall(text))
    en = len(_LATIN_RE.findall(text))
    if ar == 0 and en == 0:
        return "ltr"
    # Any meaningful Arabic presence -> rtl (Arabic-script dominance)
    if ar >= en:
        return "rtl"
    return "ltr"


# ---------- Global CSS ----------
_GLOBAL_CSS = """
<style>
    /* Base body: let Streamlit handle its own layout, only add chat tweaks */
    .finassist-msg {
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 10px;
        line-height: 1.7;
        font-size: 15px;
        white-space: pre-wrap;
        word-wrap: break-word;
    }
    .finassist-user {
        background-color: #e8f1ff;
        border: 1px solid #c4d8ff;
    }
    .finassist-assistant {
        background-color: #f7f7f9;
        border: 1px solid #e1e1e6;
    }
    .finassist-sources {
        font-size: 13px;
        color: #555;
        margin-top: 6px;
    }
    .finassist-source-tag {
        display: inline-block;
        background: #eef2ff;
        color: #3730a3;
        padding: 2px 6px;
        border-radius: 6px;
        margin-right: 4px;
        font-family: monospace;
        font-size: 12px;
    }
    .finassist-meta {
        font-size: 12px;
        color: #777;
        margin-top: 4px;
    }
    /* RTL paragraph: force alignment and punctuation on the left side */
    .finassist-rtl {
        direction: rtl;
        text-align: right;
    }
    .finassist-ltr {
        direction: ltr;
        text-align: left;
    }
</style>
"""


def inject_global_css() -> None:
    """Inject the global CSS once per session."""
    if "finassist_css_injected" not in st.session_state:
        st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)
        st.session_state["finassist_css_injected"] = True


# ---------- Message rendering ----------
def _esc(text: str) -> str:
    """Minimal HTML escaping so user content can't inject tags."""
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
    )


def render_message(
    text: str,
    role: Literal["user", "assistant"],
    citations: list | None = None,
    meta: str | None = None,
) -> None:
    """Render one chat message bubble with auto RTL/LTR direction."""
    direction = detect_direction(text)
    dir_class = "finassist-rtl" if direction == "rtl" else "finassist-ltr"
    role_class = "finassist-user" if role == "user" else "finassist-assistant"

    safe = _esc(text)
    html = f'<div class="finassist-msg {role_class} {dir_class}">{safe}</div>'
    st.markdown(html, unsafe_allow_html=True)

    # Optional citations row (only for assistant messages)
    if role == "assistant" and citations:
        tags = "".join(
            f'<span class="finassist-source-tag">{_esc(c)}</span>'
            for c in citations
        )
        st.markdown(
            f'<div class="finassist-sources">Citations: {tags}</div>',
            unsafe_allow_html=True,
        )

    # Optional meta line (latency, tokens, etc.)
    if meta:
        st.markdown(
            f'<div class="finassist-meta">{_esc(meta)}</div>',
            unsafe_allow_html=True,
        )