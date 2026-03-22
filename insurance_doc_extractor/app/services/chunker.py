"""
app/services/chunker.py
────────────────────────
Smart chunking for large documents that exceed LLM context limits.

Strategy:
  • CSV / Excel  → split by row count (50–100 rows per chunk)
  • PDF / DOCX   → split by page/section markers or fixed char window

Overlap:
  • Row-based chunks share no rows (no overlap needed — tabular data is atomic).
  • Text-based chunks share a small trailing snippet (~200 chars) to avoid
    splitting a record across two chunks.

All helpers are pure functions — no I/O, easy to unit test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from sqlalchemy import text

# ── Config constants ───────────────────────────────────────────────────────

# Tabular (CSV / XLSX)
ROWS_PER_CHUNK: int = 75          # rows per chunk
HEADER_ROWS: int = 3              # how many leading lines are the "header"

# Text (PDF / DOCX)
CHARS_PER_CHUNK: int = 8_000      # target chars per chunk
OVERLAP_CHARS: int = 200          # trailing overlap to catch cross-chunk records

# Safety: never emit a chunk smaller than this (would confuse the LLM)
MIN_CHUNK_CHARS: int = 100


# ── Chunk dataclass ────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    index: int          # 0-based chunk number
    total: int          # total number of chunks
    text: str           # the chunk content
    is_last: bool       # True for the final chunk

    @property
    def label(self) -> str:
        return f"chunk {self.index + 1}/{self.total}"


# ── Tabular chunker (CSV / XLSX rendered text) ─────────────────────────────

def _split_tabular(text: str) -> list[str]:
    """
    Split a tabular text (from pandas .to_string()) into row chunks.

    The first HEADER_ROWS lines are considered a header and prepended to
    every chunk so the LLM always has column context.
    """
    lines = text.splitlines()
    if len(lines) <= HEADER_ROWS:
        return [text]   # tiny file — return as-is

    header = lines[:HEADER_ROWS]
    data_lines = lines[HEADER_ROWS:]

    chunks: list[str] = []
    for i in range(0, len(data_lines), ROWS_PER_CHUNK):
        batch = data_lines[i : i + ROWS_PER_CHUNK]
        chunk_text = "\n".join(header + batch)
        if len(chunk_text.strip()) >= MIN_CHUNK_CHARS:
            chunks.append(chunk_text)

    return chunks or [text]


# ── Text chunker (PDF / DOCX) ──────────────────────────────────────────────

# Try to split on PDF page markers left by pdfplumber, or double-newlines.
_PAGE_BOUNDARY_RE = re.compile(
    r"(?:\n{3,}|(?<=\n)(?=Page \d+\s*\n)|(?<=\n)(?=-{5,}\n))",
    re.IGNORECASE,
)


def _split_text(text: str) -> list[str]:
    """
    Split a text document into overlapping char-window chunks.

    Prefers natural page/paragraph boundaries; falls back to hard character
    windows when the text has no boundaries.
    """
    # Try natural boundaries first
    segments = _PAGE_BOUNDARY_RE.split(text)
    segments = [s.strip() for s in segments if s.strip()]

    if not segments:
        segments = [text]

    # Merge segments into CHARS_PER_CHUNK windows
    chunks: list[str] = []
    current = ""

    for seg in segments:
        if len(current) + len(seg) + 1 <= CHARS_PER_CHUNK:
            current = (current + "\n" + seg).strip() if current else seg
        else:
            if current and len(current) >= MIN_CHUNK_CHARS:
                chunks.append(current)
                # Carry overlap forward
                overlap = current[-OVERLAP_CHARS:] if len(current) > OVERLAP_CHARS else current
                current = (overlap + "\n" + seg).strip()
            else:
                current = seg

    if current and len(current) >= MIN_CHUNK_CHARS:
        chunks.append(current)

    # If still nothing, hard-split by CHARS_PER_CHUNK
    if not chunks:
        for i in range(0, len(text), CHARS_PER_CHUNK - OVERLAP_CHARS):
            window = text[i : i + CHARS_PER_CHUNK]
            if len(window.strip()) >= MIN_CHUNK_CHARS:
                chunks.append(window)

    return chunks or [text]


# ── Public API ─────────────────────────────────────────────────────────────

_TABULAR_EXTENSIONS = {".csv", ".xlsx"}
_TEXT_EXTENSIONS    = {".pdf", ".docx", ".txt"}


def chunk_document(text: str, filename: str) -> list[TextChunk]:
    """
    Split *text* into a list of TextChunk objects.

    Args:
        text:     The full extracted document text.
        filename: Original filename — used to choose the chunking strategy.

    Returns:
        A list of TextChunk objects.  If the document is small enough to
        fit in one chunk, a single-element list is returned.
    """
    import os
    ext = os.path.splitext(filename)[1].lower()

    if ext in _TABULAR_EXTENSIONS:
        raw_chunks = _split_tabular(text)
    elif ext in _TEXT_EXTENSIONS:
        raw_chunks = _split_text(text)
    else:
        raw_chunks = _split_text(text)  # safe fallback for unknown types

    total = len(raw_chunks)
    return [
        TextChunk(
            index=i,
            total=total,
            text=chunk,
            is_last=(i == total - 1),
        )
        for i, chunk in enumerate(raw_chunks)
    ]


def needs_chunking(text: str) -> bool:
    """Return True if the text is long enough to warrant chunking."""
    return len(text) > CHARS_PER_CHUNK