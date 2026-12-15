"""
loader.py
---------
Load the FinNova knowledge base files and split each into English and Arabic documents.

Each source file contains:
  - A shared header with metadata (Document ID, Title, Version, Effective Date)
  - An [ENGLISH SECTION ...] block
  - An [ARABIC SECTION / القسم العربي ...] block

This module splits those into two Document objects per file.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


# ---------- Data model ----------
@dataclass
class Document:
    doc_id: str
    source_file: str
    title: str
    version: str
    effective_date: str
    lang: str          # "en" or "ar"
    content: str


# ---------- Regex patterns ----------
EN_SECTION_START = re.compile(r"\[\s*ENGLISH SECTION[^\]]*\]", re.IGNORECASE)
AR_SECTION_START = re.compile(r"\[\s*(?:ARABIC SECTION|القسم العربي)[^\]]*\]", re.IGNORECASE)

META_PATTERNS = {
    "doc_id":         [r"Document ID\s*:\s*(.+)",     r"معرّف المستند\s*:\s*(.+)"],
    "title":          [r"Title\s*:\s*(.+)",           r"العنوان\s*:\s*(.+)"],
    "version":        [r"Version\s*:\s*(.+)",         r"الإصدار\s*:\s*(.+)"],
    "effective_date": [r"Effective Date\s*:\s*(.+)",  r"تاريخ السريان\s*:\s*(.+)"],
}

TRAILING_BANNER = re.compile(r"\n={10,}[^\n]*\s*$", re.DOTALL)


# ---------- Helpers ----------
def _extract_metadata(text: str) -> dict:
    """Return metadata fields found in the header block."""
    meta = {}
    for key, patterns in META_PATTERNS.items():
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                meta[key] = m.group(1).strip()
                break
        else:
            meta[key] = ""
    return meta


def _split_sections(text: str) -> tuple[str, str]:
    """Split the file into (english_content, arabic_content)."""
    en_match = EN_SECTION_START.search(text)
    ar_match = AR_SECTION_START.search(text)

    if not en_match or not ar_match:
        raise ValueError("Missing EN or AR section marker")
    if en_match.end() >= ar_match.start():
        raise ValueError("EN section marker must appear before AR marker")

    en_content = text[en_match.end():ar_match.start()].strip()
    ar_content = text[ar_match.end():].strip()

    # Strip trailing ==== banner lines
    ar_content = TRAILING_BANNER.sub("", ar_content).strip()
    en_content = TRAILING_BANNER.sub("", en_content).strip()

    return en_content, ar_content


# ---------- Public API ----------
def load_file(path: Path) -> List[Document]:
    """Load a single txt file into two Document objects (EN + AR)."""
    text = path.read_text(encoding="utf-8")
    meta = _extract_metadata(text)
    en_content, ar_content = _split_sections(text)

    base = dict(
        doc_id=meta["doc_id"] or path.stem,
        source_file=path.name,
        title=meta["title"],
        version=meta["version"],
        effective_date=meta["effective_date"],
    )

    return [
        Document(lang="en", content=en_content, **base),
        Document(lang="ar", content=ar_content, **base),
    ]


def load_all(raw_dir: Path) -> List[Document]:
    """Load all *.txt files in raw_dir."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {raw_dir}")

    docs: List[Document] = []
    for f in files:
        docs.extend(load_file(f))
    return docs