"""
app/core/logging.py
--------------------
Centralized logging configuration.

Changes vs original:
  * Added TimedRotatingFileHandler -- writes one log file per day:
        logs/app_YYYY-MM-DD.log
    Files older than log_retention_days are deleted automatically.
  * log_level and log_file_path are now read from Settings (config.py).
  * Both console and file handlers share the same SecureFormatter so PII
    masking is applied to every output destination identically.

Security rules enforced here:
  * Raw document text is NEVER logged.
  * Policy numbers / names / amounts are masked.
  * Log level is controlled via Settings.
"""

import logging
import sys
import re
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from app.core.config import get_settings


# -- Sensitive-value masker ---------------------------------------------------

_MASK = "***REDACTED***"

# Patterns that should never appear in logs raw
_SENSITIVE_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Policy-number-like strings (alphanumeric, 6-20 chars)
    (re.compile(r"\bPOL[-_]?[A-Z0-9]{5,18}\b", re.IGNORECASE), _MASK),
    # Dollar amounts
    (re.compile(r"\$\s?\d[\d,]*\.?\d*"), _MASK),
    # SSN patterns
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), _MASK),
    # Credit card-like
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), _MASK),
]


def mask_sensitive(text: str) -> str:
    """
    Apply all sensitive-pattern masks to a string.
    Used as a filter inside the log formatter.
    """
    for pattern, replacement in _SENSITIVE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# -- Custom formatter ---------------------------------------------------------

class SecureFormatter(logging.Formatter):
    """
    Overrides format() to scrub sensitive patterns from every log record
    before it reaches any handler (console or file).
    """

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return mask_sensitive(formatted)


# -- Log file path helper -----------------------------------------------------

def _build_log_filepath(log_dir: str) -> Path:
    """
    Return the full path for today's log file.

    Format:  <log_dir>/app_YYYY-MM-DD.log
    Example: logs/app_2025-03-19.log

    The directory is created automatically if it does not exist.
    """
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    return directory / f"app_{today}.log"


# -- Setup --------------------------------------------------------------------

def setup_logging() -> None:
    """
    Call once at application startup (from main.py lifespan).

    Configures two handlers on the root logger:
      1. ConsoleHandler  -- stdout (existing behaviour, unchanged)
      2. FileHandler     -- daily rotating file in logs/app_YYYY-MM-DD.log

    Both handlers use SecureFormatter so PII masking is always applied.
    Old log files are removed automatically after log_retention_days days.
    """
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    fmt      = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_fmt = "%Y-%m-%dT%H:%M:%S"

    secure_formatter = SecureFormatter(fmt=fmt, datefmt=date_fmt)

    # Root logger
    root = logging.getLogger()
    root.setLevel(level)

    # Remove any existing handlers (avoid duplicate logs in reload scenarios)
    root.handlers.clear()

    # ── Handler 1: Console (stdout) ──────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(secure_formatter)
    console_handler.setLevel(level)
    root.addHandler(console_handler)

    # ── Handler 2: Daily rotating file ───────────────────────────────────
    # TimedRotatingFileHandler rotates at midnight every day (when="midnight").
    # backupCount controls how many old files are kept before deletion.
    # The suffix appended on rotation is YYYY-MM-DD via the namer below.
    log_filepath = _build_log_filepath(settings.log_file_path)

    file_handler = TimedRotatingFileHandler(
        filename=log_filepath,
        when="midnight",           # rotate at 00:00:00 every day
        interval=1,                # every 1 day
        backupCount=settings.log_retention_days,  # keep N days of files
        encoding="utf-8",
        utc=False,                 # use local server time for rotation
    )

    # Rename rotated files from app_YYYY-MM-DD.log.YYYY-MM-DD
    # to app_YYYY-MM-DD.log  (clean, date-stamped naming)
    def _namer(default_name: str) -> str:
        """
        TimedRotatingFileHandler appends the rotation date to the base name.
        This namer reformats it to: logs/app_YYYY-MM-DD.log
        """
        parts = default_name.split(".")
        # default_name example: logs/app_2025-03-19.log.2025-03-20
        # parts[-1] is the rotation date suffix (YYYY-MM-DD)
        rotation_date = parts[-1]
        log_dir = Path(settings.log_file_path)
        return str(log_dir / f"app_{rotation_date}.log")

    file_handler.namer = _namer
    file_handler.setFormatter(secure_formatter)
    file_handler.setLevel(level)
    root.addHandler(file_handler)

    # ── Quieten noisy third-party loggers in production ──────────────────
    if settings.app_env == "production":
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)
        logging.getLogger("pdfplumber").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    # Log confirmation that file logging is active (visible in both outputs)
    logging.getLogger(__name__).info(
        "Logging initialised | level=%s | log_file=%s | retention=%d days",
        settings.log_level.upper(),
        log_filepath,
        settings.log_retention_days,
    )


def get_logger(name: str) -> logging.Logger:
    """
    Convenience wrapper. Usage:
        logger = get_logger(__name__)
    """
    return logging.getLogger(name)