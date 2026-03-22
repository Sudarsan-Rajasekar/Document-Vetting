"""
app/validators/schema_validator.py
────────────────────────────────────
Validates the LLM extraction result against the strict domain model.

Changes vs original:
  • Tolerates "Last, First" combined name format — splits it automatically
    when last_name is "NA" but first_name contains a comma.
  • "NA" is a valid value for optional fields — validation only fails on
    genuine Pydantic structural errors, not missing optional data.
  • _clean_amount() strips currency symbols (₹, $, £) and thousands commas.
  • Detailed per-field failure logging (field paths only, never values).

Retry contract:
  • The orchestrator calls validate_extraction().
  • SchemaValidationFailedError → caller may retry the entire extraction.
  • This module is stateless — validates one result at a time.
"""

import re

from pydantic import ValidationError

from app.models.schemas import (
    LLMExtractionResult,
    ExtractedPaymentDocument,
    PolicyRecord,
)
from app.core.exceptions import SchemaValidationFailedError
from app.core.logging import get_logger

logger = get_logger(__name__)

_NA = "NA"

# Matches "Reddy, Manoj"  /  "Smith, John Michael"
_LAST_FIRST_RE = re.compile(r"^([^,]+),\s*(.+)$")


def _normalise_name(first: str, last: str) -> tuple[str, str]:
    """
    Normalise first_name / last_name from the LLM.

    Handles common cases:
      1. LLM put the full "Last, First" name in first_name, last_name="NA"
         → split on comma: first="Manoj", last="Reddy"
      2. LLM put the full "Last, First" name in last_name, first_name="NA"
         → same split
      3. Both present normally → return as-is
    """
    # Case 1: combined name landed in first_name
    if last.upper() == _NA and "," in first:
        m = _LAST_FIRST_RE.match(first)
        if m:
            return m.group(2).strip(), m.group(1).strip()  # (first, last)

    # Case 2: combined name landed in last_name
    if first.upper() == _NA and "," in last:
        m = _LAST_FIRST_RE.match(last)
        if m:
            return m.group(2).strip(), m.group(1).strip()  # (first, last)

    # Case 3: normal
    return first, last


def _clean_amount(amount: str) -> str:
    """
    Strip currency symbols and thousands separators from amount strings.
    Examples:
        "₹7,181.26"  → "7181.26"
        "$1,234.56"  → "1234.56"
        "1234.56"    → "1234.56"   (unchanged)
        "NA"         → "NA"        (unchanged)
    """
    if amount.upper() == _NA:
        return _NA
    # Remove currency symbols and whitespace
    cleaned = re.sub(r"[₹$£€\s]", "", amount)
    # Remove thousands separators — commas between digits
    cleaned = re.sub(r"(\d),(\d)", r"\1\2", cleaned)
    # Keep only digits, decimal point, minus sign
    cleaned = re.sub(r"[^\d.\-]", "", cleaned)
    return cleaned if cleaned else amount


def validate_extraction(result: LLMExtractionResult) -> ExtractedPaymentDocument:
    """
    Map LLMExtractionResult → ExtractedPaymentDocument.

    Applies name normalisation and amount cleaning before Pydantic validation
    so that common LLM formatting quirks don't cause unnecessary retries.

    Args:
        result: Raw extraction result from the LLM.

    Returns:
        ExtractedPaymentDocument — clean, validated domain object.

    Raises:
        SchemaValidationFailedError — structural validation failure.
    """
    try:
        records: list[PolicyRecord] = []

        for r in result.records:
            first, last = _normalise_name(r.first_name, r.last_name)
            amount = _clean_amount(r.amount)

            records.append(
                PolicyRecord(
                    policy_number=r.policy_number,
                    first_name=first,
                    last_name=last,
                    amount=amount,
                )
            )

        document = ExtractedPaymentDocument(
            group_code=result.group_code,
            bill_date=result.bill_date,
            records=records,
        )

        logger.info(
            "Schema validation passed: group_code='%s' bill_date_present=%s records=%d",
            result.group_code,
            result.bill_date != _NA,
            len(records),
        )
        return document

    except ValidationError as exc:
        # Log field paths only — never log values (PII risk)
        failed_fields = [str(err["loc"]) for err in exc.errors()]
        logger.warning("Schema validation failed on fields: %s", failed_fields)
        raise SchemaValidationFailedError(
            f"Pydantic validation failed: {failed_fields}"
        ) from exc