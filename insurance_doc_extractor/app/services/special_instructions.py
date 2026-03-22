"""
app/services/special_instructions.py
──────────────────────────────────────
Manages persistent storage of "special instructions" supplied by the API
caller across requests.

Rules:
  • Instructions are stored one-per-line in a local .txt file.
  • Appending never overwrites existing content.
  • Blank / whitespace-only instructions are silently ignored (no-op).
  • The file is created automatically on first write.
  • On read, the full file content is returned as a single string ready
    to be injected into the system prompt.  Returns "" if the file does
    not yet exist or is empty.

File location: controlled by SPECIAL_INSTRUCTIONS_FILE_PATH (default
  "data/special_instructions.txt").  Override via environment variable or
  pass an explicit path to each function for testing.
"""

import os
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)

# ── File path ──────────────────────────────────────────────────────────────

# Default location: project-root/data/special_instructions.txt
# Can be overridden by setting the SPECIAL_INSTRUCTIONS_FILE_PATH env var.
SPECIAL_INSTRUCTIONS_FILE_PATH: str = os.getenv(
    "SPECIAL_INSTRUCTIONS_FILE_PATH",
    "data/special_instructions.txt",
)


# ── Storage helpers ────────────────────────────────────────────────────────

def append_special_instruction(
    instruction: str,
    file_path: str = SPECIAL_INSTRUCTIONS_FILE_PATH,
) -> None:
    """
    Persist a new special instruction to the local .txt file.

    Behaviour:
      • Creates the file (and any missing parent directories) if needed.
      • Appends the instruction as a new line — never overwrites existing lines.
      • Silently skips blank or whitespace-only input.

    Args:
        instruction: The instruction text from the API caller.
        file_path:   Path to the storage file (override for tests).
    """
    cleaned = instruction.strip()
    if not cleaned:
        logger.debug("append_special_instruction: empty input — skipping")
        return

    path = Path(file_path)

    # Ensure parent directory exists (e.g. "data/")
    path.parent.mkdir(parents=True, exist_ok=True)

    # Open in append mode — creates the file if it does not exist.
    # Each instruction is written on its own line.
    with path.open("a", encoding="utf-8") as fh:
        fh.write(cleaned + "\n")

    logger.info(
        "Special instruction appended to '%s' (%d chars)", file_path, len(cleaned)
    )


def load_special_instructions(
    file_path: str = SPECIAL_INSTRUCTIONS_FILE_PATH,
) -> str:
    """
    Read all stored special instructions from the .txt file.

    Returns:
        A single string containing every stored instruction, separated by
        newlines.  Returns "" if the file does not exist or is empty.

    Args:
        file_path: Path to the storage file (override for tests).
    """
    path = Path(file_path)

    if not path.exists():
        logger.debug("load_special_instructions: file '%s' not found — no stored instructions", file_path)
        return ""

    content = path.read_text(encoding="utf-8").strip()

    if not content:
        logger.debug("load_special_instructions: file '%s' is empty", file_path)
        return ""

    logger.info(
        "Loaded special instructions from '%s' (%d chars, %d lines)",
        file_path, len(content), content.count("\n") + 1,
    )
    return content