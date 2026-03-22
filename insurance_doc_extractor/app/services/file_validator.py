"""
app/services/file_validator.py
───────────────────────────────
Layer 1 of the pipeline: validate the uploaded file BEFORE touching its content.

Checks (in order):
  1. File size ≤ MAX_FILE_SIZE_MB
  2. Extension is in the allowed set
  3. Declared MIME type matches expected MIME for that extension
  4. Sanitize filename (strip path traversal, special chars)

Uses python-magic for real MIME sniffing (reads file bytes, not just the
extension).  This prevents e.g. a PHP script renamed to .pdf.
"""

import os
import re
import tempfile
import magic  # python-magic (libmagic binding)
from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import (
    UnsupportedFileTypeError,
    FileSizeExceededError,
    InvalidMimeTypeError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Allowed file types ─────────────────────────────────────────────────────

ALLOWED_EXTENSIONS: dict[str, set[str]] = {
    ".pdf":  {"application/pdf"},
    ".xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/zip",           # xlsx is a ZIP internally; magic may report this
    },
    ".csv":  {"text/plain", "text/csv", "application/csv"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",           # docx is also a ZIP
    },
    ".txt":  {"text/plain"},         # plain-text files
}

# ── Filename sanitizer ─────────────────────────────────────────────────────

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._\- ]")


def sanitize_filename(raw_name: str) -> str:
    """
    Strip path components and all characters that are not alphanumeric,
    dots, dashes, underscores, or spaces.  Truncate to 200 chars.
    """
    # Remove any path traversal attempts
    basename = os.path.basename(raw_name)
    # Remove dangerous characters
    safe = _SAFE_FILENAME_RE.sub("_", basename)
    # Collapse multiple underscores
    safe = re.sub(r"_+", "_", safe).strip("_")
    # Truncate
    return safe[:200] or "upload"


# ── Main validator ─────────────────────────────────────────────────────────

async def validate_upload(
    file: UploadFile,
    settings: Settings,
) -> tuple[str, bytes]:
    """
    Validate the uploaded file fully.

    Returns:
        (sanitized_filename, file_bytes)

    Raises:
        FileSizeExceededError
        UnsupportedFileTypeError
        InvalidMimeTypeError
    """
    safe_name = sanitize_filename(file.filename or "upload")
    ext = os.path.splitext(safe_name)[1].lower()

    # ── 1. Extension check ────────────────────────────────────────────────
    if ext not in ALLOWED_EXTENSIONS:
        logger.warning("Rejected upload: unsupported extension '%s'", ext)
        raise UnsupportedFileTypeError(f"Extension not allowed: {ext}")

    # ── 2. Read bytes (enforcing size limit) ───────────────────────────────
    # Read in chunks to avoid loading the whole stream into memory before
    # we know the size.
    max_bytes = settings.max_file_size_bytes
    chunks: list[bytes] = []
    total = 0

    while True:
        chunk = await file.read(64 * 1024)  # 64 KB chunks
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            logger.warning(
                "Rejected upload '%s': size exceeds %d MB limit",
                safe_name,
                settings.max_file_size_mb,
            )
            raise FileSizeExceededError(
                f"File size > {settings.max_file_size_mb} MB"
            )
        chunks.append(chunk)

    file_bytes = b"".join(chunks)

    # ── 3. MIME type check (sniff actual bytes) ────────────────────────────
    mime = magic.Magic(mime=True)
    detected_mime: str = mime.from_buffer(file_bytes[:8192])
    allowed_mimes = ALLOWED_EXTENSIONS[ext]

    if detected_mime not in allowed_mimes:
        logger.warning(
            "Rejected upload '%s': declared ext '%s' but detected MIME '%s'",
            safe_name, ext, detected_mime,
        )
        raise InvalidMimeTypeError(
            f"MIME mismatch: ext={ext}, detected={detected_mime}"
        )

    logger.info(
        "File passed validation: name='%s' ext='%s' mime='%s' size=%d bytes",
        safe_name, ext, detected_mime, total,
    )
    return safe_name, file_bytes