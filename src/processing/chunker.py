"""
chunker.py
----------
Chunk documents into logically bounded, metadata-rich pieces.

Strategy (hierarchical):
  1. Split at top-level boundaries:
     - numbered headings followed by a divider ("1. TITLE\\n---")
     - FAQ entries ("Q01:" / "س01:")
  2. If a block exceeds max_chars, split at lettered sub-headers
     ("A.", "B.", "أ.", "ب.", ...).
  3. If still too large, split by paragraphs (blank lines).
  4. Merge blocks smaller than min_chars with the next block.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import List


# ---------- Regex patterns ----------
_NUMBERED_WITH_DIVIDER = re.compile(r"^\d+\.\s+[^\n]+\n-{3,}", re.MULTILINE)
_FAQ_ENTRY = re.compile(r"^(?:Q\d+|س\d+)\s*[:\-]", re.MULTILINE)
_LETTERED_EN = re.compile(r"^[A-Z]\.\s+", re.MULTILINE)
_LETTERED_AR = re.compile(r"^[\u0621-\u064A]\.\s+", re.MULTILINE)

_TOP_LEVEL_PATTERNS = [_NUMBERED_WITH_DIVIDER, _FAQ_ENTRY]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_file: str
    title: str
    lang: str
    section: str
    chunk_index: int
    content: str

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- Helpers ----------
def _starts_of(patterns: List[re.Pattern], text: str) -> List[int]:
    return sorted({m.start() for p in patterns for m in p.finditer(text)})


def _split_at(text: str, starts: List[int]) -> List[str]:
    if not starts:
        return [text.strip()] if text.strip() else []
    blocks = []
    if starts[0] > 0:
        pre = text[:starts[0]].strip()
        if pre:
            blocks.append(pre)
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        b = text[s:e].strip()
        if b:
            blocks.append(b)
    return blocks


def _split_by_paragraphs(text: str, max_chars: int) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if not cur:
            cur = p
        elif len(cur) + len(p) + 2 <= max_chars:
            cur += "\n\n" + p
        else:
            out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


def _split_oversized(block: str, max_chars: int) -> List[str]:
    if len(block) <= max_chars:
        return [block]
    sub_starts = _starts_of([_LETTERED_EN, _LETTERED_AR], block)
    if len(sub_starts) > 1:
        subs = _split_at(block, sub_starts)
        result: List[str] = []
        for s in subs:
            if len(s) <= max_chars:
                result.append(s)
            else:
                result.extend(_split_by_paragraphs(s, max_chars))
        return result
    return _split_by_paragraphs(block, max_chars)


def _extract_section(block: str) -> str:
    for line in block.split("\n"):
        line = line.strip()
        if line and not set(line) <= set("-=_ "):
            return line[:80]
    return ""


# ---------- Public API ----------
def chunk_document(doc, min_chars: int = 150, max_chars: int = 2000) -> List[Chunk]:
    top_starts = _starts_of(_TOP_LEVEL_PATTERNS, doc.content)
    blocks = _split_at(doc.content, top_starts)

    expanded: List[str] = []
    for b in blocks:
        expanded.extend(_split_oversized(b, max_chars))

    merged: List[str] = []
    i = 0
    while i < len(expanded):
        cur = expanded[i]
        while (
            len(cur) < min_chars
            and i + 1 < len(expanded)
            and len(cur) + len(expanded[i + 1]) <= max_chars
        ):
            i += 1
            cur = cur + "\n\n" + expanded[i]
        merged.append(cur)
        i += 1

    chunks: List[Chunk] = []
    for idx, content in enumerate(merged):
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}-{doc.lang}-{idx:03d}",
            doc_id=doc.doc_id,
            source_file=doc.source_file,
            title=doc.title,
            lang=doc.lang,
            section=_extract_section(content),
            chunk_index=idx,
            content=content,
        ))
    return chunks


def chunk_all(docs, **kwargs) -> List[Chunk]:
    out: List[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, **kwargs))
    return out