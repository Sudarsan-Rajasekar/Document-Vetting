"""
app/services/merger.py
───────────────────────
Merges multiple LLMExtractionResult objects (one per chunk) into a single
consolidated result.

Merge rules (all documented in requirements):
  • group_code  → use the FIRST non-"NA" value found across chunks.
  • bill_date   → use the FIRST non-"NA" value found across chunks.
  • records     → concatenate all records; deduplicate by policy_number
                  (keep first occurrence).
  • confidence  → weighted average by number of records per chunk.

Conflicts (e.g. two chunks return different group_codes) are logged as
warnings but do NOT raise errors — the first value wins.
"""

from __future__ import annotations

from typing import Sequence

from app.models.schemas import LLMExtractionResult, LLMRecordResult, ConfidenceBreakdown
from app.core.logging import get_logger

logger = get_logger(__name__)

_NA = "NA"


def _pick_first(values: list[str], field: str) -> str:
    """Return the first non-NA value; log a warning if values conflict."""
    non_na = [v for v in values if v and v.upper() != _NA]
    if not non_na:
        return _NA

    unique = list(dict.fromkeys(non_na))   # preserve order, deduplicate
    if len(unique) > 1:
        logger.warning(
            "Conflict in field '%s' across chunks — using first value '%s'. "
            "All values seen: %s",
            field, unique[0], unique,
        )
    return unique[0]


def merge_chunk_results(results: Sequence[LLMExtractionResult]) -> LLMExtractionResult:
    """
    Merge a sequence of per-chunk extraction results into one.

    Args:
        results: One LLMExtractionResult per chunk, in chunk order.

    Returns:
        A single merged LLMExtractionResult.
    """
    if not results:
        raise ValueError("merge_chunk_results received an empty results list")

    if len(results) == 1:
        return results[0]

    # ── Scalar fields (first non-NA wins) ─────────────────────────────────
    group_code = _pick_first([r.group_code for r in results], "group_code")
    bill_date  = _pick_first([r.bill_date  for r in results], "bill_date")

    # ── Records — concatenate + deduplicate by policy_number ──────────────
    seen_policies: set[str] = set()
    merged_records: list[LLMRecordResult] = []

    for chunk_idx, result in enumerate(results):
        for rec in result.records:
            key = rec.policy_number.strip().upper() if rec.policy_number != _NA else None
            if key and key in seen_policies:
                logger.debug(
                    "Skipping duplicate policy_number='%s' from chunk %d",
                    rec.policy_number, chunk_idx,
                )
                continue
            if key:
                seen_policies.add(key)
            merged_records.append(rec)

    # ── Confidence — weighted average by record count ──────────────────────
    total_records = sum(len(r.records) for r in results)
    if total_records == 0:
        avg_confidence = sum(r.confidence for r in results) / len(results)
    else:
        avg_confidence = sum(
            r.confidence * len(r.records) for r in results
        ) / total_records

    avg_confidence = round(avg_confidence, 4)

    logger.info(
        "Merge complete: %d chunks → %d records | group_code='%s' | "
        "bill_date='%s' | avg_confidence=%.4f",
        len(results), len(merged_records), group_code, bill_date, avg_confidence,
    )

    # ── Merge confidence breakdowns ───────────────────────────────────────
    breakdowns = [r.confidence_breakdown for r in results if r.confidence_breakdown is not None]
    merged_breakdown: ConfidenceBreakdown | None = None

    if breakdowns:
        def _wavg(attr: str) -> float:
            total = sum(len(r.records) for r in results if r.confidence_breakdown)
            if total == 0:
                return sum(getattr(b, attr) for b in breakdowns) / len(breakdowns)
            return sum(
                getattr(r.confidence_breakdown, attr) * len(r.records)
                for r in results if r.confidence_breakdown
            ) / total

        notes_parts = [b.notes for b in breakdowns if b.notes.strip()]
        merged_breakdown = ConfidenceBreakdown(
            completeness=round(_wavg("completeness"), 4),
            consistency=round(_wavg("consistency"), 4),
            clarity=round(_wavg("clarity"), 4),
            record_count=round(_wavg("record_count"), 4),
            notes=" | ".join(notes_parts) if notes_parts else "",
        )

    return LLMExtractionResult(
        group_code=group_code,
        bill_date=bill_date,
        records=merged_records,
        confidence=avg_confidence,
        confidence_breakdown=merged_breakdown,
    )