"""
app/models/schemas.py
──────────────────────
Pydantic models for LLM responses and API output.

  • ConfidenceBreakdown — per-component scoring from the LLM.
  • LLMExtractionResult — carries optional confidence_breakdown.
  • SuccessResponse     — exposes confidence_breakdown so callers know
                          WHY a score is low.
  • PolicyRecord        — final validated record with first_name, last_name,
                          amount (matches what schema_validator.py builds).
"""

from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


# ══════════════════════════════════════════════════════════════════════════
# LLM internal models  (raw output from the model, before validation)
# ══════════════════════════════════════════════════════════════════════════

class LLMSecurityAndClassificationResult(BaseModel):
    is_malicious: bool
    malicious_reason: str = ""
    is_payment_related: bool
    payment_confidence: float


class LLMRecordResult(BaseModel):
    """One extracted policy record exactly as returned by the LLM."""
    policy_number: str = "NA"
    first_name: str = "NA"
    last_name: str = "NA"
    amount: str = "NA"


class ConfidenceBreakdown(BaseModel):
    """
    Per-component confidence scores returned by the LLM.
    Each component is 0.0-1.0.
    The notes field explains any low or uncertain scores in plain English.
    """
    completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    consistency: float  = Field(default=0.0, ge=0.0, le=1.0)
    clarity: float      = Field(default=0.0, ge=0.0, le=1.0)
    record_count: float = Field(default=0.0, ge=0.0, le=1.0)
    notes: str = ""


class LLMExtractionResult(BaseModel):
    group_code: str = "NA"
    bill_date: str = "NA"
    records: list[LLMRecordResult] = []
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: Optional[ConfidenceBreakdown] = None


# ══════════════════════════════════════════════════════════════════════════
# Validated / output models  (after schema_validator runs)
# ══════════════════════════════════════════════════════════════════════════

class PolicyRecord(BaseModel):
    """
    One validated policy record in the final API response.

    Fields must match exactly what schema_validator.validate_extraction()
    passes to PolicyRecord(...):
        policy_number, first_name, last_name, amount
    """
    policy_number: str
    first_name: str
    last_name: str
    amount: str


class ExtractedPaymentDocument(BaseModel):
    group_code: str
    bill_date: str
    records: list[PolicyRecord]


# ══════════════════════════════════════════════════════════════════════════
# API response models
# ══════════════════════════════════════════════════════════════════════════

class SuccessResponse(BaseModel):
    """
    Top-level API response for a successful extraction.

    Fields:
        data                 - structured payment document
        confidence           - overall score 0.0-1.0
        confidence_breakdown - per-component scores + LLM notes explaining
                               exactly why any score is low
        chunks_processed     - number of chunks the document was split into
                               (1 for small files, N for large ones)
    """
    data: ExtractedPaymentDocument
    confidence: float
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    chunks_processed: int = 1


class ErrorResponse(BaseModel):
    """Returned when any pipeline stage fails."""
    status: Literal["error"] = "error"
    error: str      # machine-readable e.g. "SchemaValidationFailedError"
    message: str    # human-readable, safe for public consumption