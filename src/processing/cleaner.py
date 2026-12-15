"""
cleaner.py
----------
Text cleaning and Arabic normalization utilities for FinAssist AI.

  - clean_text()       : safe cleaning that preserves ASCII tables and readability.
  - normalize_arabic() : aggressive normalization for keyword search (BM25).
"""
from __future__ import annotations

import re
import unicodedata

# Zero-width and directional control chars
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Arabic diacritics (tashkeel) and tatweel
_AR_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_AR_ALEF_RE = re.compile(r"[إأآا]")


def _is_table_line(line: str) -> bool:
    """Detect ASCII table rows so we can keep their internal spacing."""
    s = line.lstrip()
    return s.startswith("|") or s.startswith("+-") or s.startswith("+=")


def clean_text(text: str) -> str:
    """Clean raw text while preserving tables and structure."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE_RE.sub("", text)

    out = []
    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        if _is_table_line(line):
            out.append(line)                    # keep internal spacing
        else:
            out.append(_MULTI_SPACE_RE.sub(" ", line.strip()))

    text = "\n".join(out)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def normalize_arabic(text: str) -> str:
    """Aggressive Arabic normalization for BM25 keyword search."""
    text = _AR_DIACRITICS_RE.sub("", text)
    text = _AR_ALEF_RE.sub("ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text