"""
app/services/text_extractor.py
───────────────────────────────
Layer 3: Extract raw text from the uploaded file.

Supported formats:
  PDF  → pdfplumber (primary) with PyPDF2 as fallback
  XLSX → openpyxl + pandas
  CSV  → pandas
  DOCX → python-docx

Security rules:
  ⚠  Raw extracted text is NEVER logged (could contain PII).
  ⚠  Temporary files are deleted immediately after extraction.
  ⚠  We cap extracted text at 50 000 chars to avoid prompt-stuffing.
"""

import io
import os
import tempfile
import uuid
from pathlib import Path

import pdfplumber
import PyPDF2
import pandas as pd
import openpyxl
from docx import Document

from app.core.exceptions import TextExtractionError
from app.core.logging import get_logger

logger = get_logger(__name__)

# Safety cap: max characters passed to the LLM
_MAX_TEXT_CHARS = 50_000


def _extract_pdf(file_bytes: bytes) -> str:
    """Try pdfplumber first; fall back to PyPDF2 for encrypted/unusual PDFs."""
    text_parts: list[str] = []

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
        combined = "\n".join(text_parts).strip()
        if combined:
            return combined
    except Exception as primary_err:
        logger.debug("pdfplumber failed, trying PyPDF2: %s", primary_err)

    # Fallback: PyPDF2
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts).strip()
    except Exception as fallback_err:
        raise TextExtractionError(f"PDF extraction failed: {fallback_err}") from fallback_err


def _extract_xlsx(file_bytes: bytes) -> str:
    """Read all sheets of an XLSX and convert to a flat text representation."""
    try:
        all_sheets: list[str] = []
        xls = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, engine="openpyxl")
        for sheet_name, df in xls.items():
            # Fill NaN with empty string for clean text output
            df = df.fillna("")
            sheet_text = f"[Sheet: {sheet_name}]\n{df.to_string(index=False)}"
            all_sheets.append(sheet_text)
        return "\n\n".join(all_sheets).strip()
    except Exception as e:
        raise TextExtractionError(f"XLSX extraction failed: {e}") from e


def _extract_csv(file_bytes: bytes) -> str:
    """Parse CSV with pandas — try utf-8 then latin-1 encoding."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            df = df.fillna("")
            return df.to_string(index=False).strip()
        except UnicodeDecodeError:
            continue
        except Exception as e:
            raise TextExtractionError(f"CSV extraction failed: {e}") from e
    raise TextExtractionError("CSV: unable to determine file encoding")


def _extract_docx(file_bytes: bytes) -> str:
    """Extract all paragraph text from a DOCX document."""
    try:
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also extract table cell content
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs).strip()
    except Exception as e:
        raise TextExtractionError(f"DOCX extraction failed: {e}") from e


def _extract_txt(file_bytes: bytes) -> str:
    """Extract text from a plain-text (.txt) file.

    Encoding detection order mirrors the CSV extractor: utf-8, then
    latin-1, then cp1252.  latin-1 is a catch-all for arbitrary 8-bit
    byte sequences so the final fallback will never raise UnicodeDecodeError.
    """
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return file_bytes.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    raise TextExtractionError("TXT: unable to determine file encoding")


# ── Dispatcher ─────────────────────────────────────────────────────────────

_EXTRACTOR_MAP = {
    ".pdf":  _extract_pdf,
    ".xlsx": _extract_xlsx,
    ".csv":  _extract_csv,
    ".docx": _extract_docx,
    ".txt":  _extract_txt,
}


async def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Dispatch to the correct extractor based on file extension.

    Returns:
        Extracted text string (capped at _MAX_TEXT_CHARS).

    Raises:
        TextExtractionError on failure.

    Note:
        This function works entirely in-memory.  No temp files are written
        to disk unless the underlying library forces it (none of the four
        do so for in-memory BytesIO inputs).
        Raw text is intentionally NOT logged here.
    """
    ext = os.path.splitext(filename)[1].lower()
    extractor = _EXTRACTOR_MAP.get(ext)

    if extractor is None:
        raise TextExtractionError(f"No extractor registered for extension: {ext}")

    logger.info("Extracting text from '%s' (ext=%s)", filename, ext)

    raw_text: str = extractor(file_bytes)

    if not raw_text.strip():
        raise TextExtractionError("Extracted text is empty — document may be image-based or blank")

    # Cap to avoid massive LLM prompts / prompt-stuffing attacks
    if len(raw_text) > _MAX_TEXT_CHARS:
        logger.warning(
            "Extracted text truncated from %d to %d chars for safety",
            len(raw_text), _MAX_TEXT_CHARS,
        )
        raw_text = raw_text[:_MAX_TEXT_CHARS]

    # Log only the character count — never the content
    logger.info("Text extraction complete: %d characters", len(raw_text))
    return raw_text