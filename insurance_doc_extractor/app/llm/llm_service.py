"""
app/llm/llm_service.py
───────────────────────
High-level LLM service: each function represents one LLM pipeline step.

Changes vs original:
  • run_extraction() now accepts:
      - filename        → forwarded to prompt builder for group_code hint
      - custom_instructions → forwarded to prompt builder
      - chunk_index / chunk_total → for per-chunk prompt context
  • call_llm() receives a call_label so [TIMER] logs are labelled.
  • safe_parse_json() is async and accepts the improved 3-stage parser.
"""

from app.llm.llm_router import call_llm, safe_parse_json, SECURITY_SCHEMA, EXTRACTION_SCHEMA
from app.llm.prompts import (
    SECURITY_AND_CLASSIFICATION_SYSTEM_PROMPT,
    build_extraction_prompt,
)
from app.models.schemas import (
    LLMSecurityAndClassificationResult,
    LLMExtractionResult,
)
from app.core.config import get_settings
from app.core.exceptions import (
    LLMCallFailedError,
    PromptInjectionError,
    NonPaymentFileError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


async def run_security_and_classification(
    document_text: str,
) -> LLMSecurityAndClassificationResult:
    """
    Single LLM call that covers:
      • Prompt injection / malicious content detection
      • Payment-file classification

    Raises:
        PromptInjectionError  — malicious content detected.
        NonPaymentFileError   — not a payment-related document.
        LLMCallFailedError    — LLM call itself failed.
    """
    logger.info("Running combined security + classification LLM check")

    raw_response = await call_llm(
        system_prompt=SECURITY_AND_CLASSIFICATION_SYSTEM_PROMPT,
        user_content=document_text,
        temperature=0.0,
        max_tokens=400,
        call_label="security_classification",
        output_schema=SECURITY_SCHEMA,          # Structured Outputs: security schema
    )

    parsed = await safe_parse_json(raw_response)

    try:
        result = LLMSecurityAndClassificationResult(**parsed)
    except Exception as exc:
        logger.error("Failed to parse security/classification response: %s", exc)
        raise LLMCallFailedError(f"Malformed security/classification response: {exc}") from exc

    logger.info(
        "Security check: is_malicious=%s | is_payment_related=%s | payment_confidence=%.2f",
        result.is_malicious,
        result.is_payment_related,
        result.payment_confidence,
    )

    if not result.is_payment_related:
        logger.warning(
            "Document is not payment-related (confidence=%.2f)", result.payment_confidence
        )
        raise NonPaymentFileError(
            f"Not payment-related, confidence={result.payment_confidence:.2f}"
        )

    if result.is_malicious:
        logger.warning("Malicious content detected: reason='%s'", result.malicious_reason)
        raise PromptInjectionError(result.malicious_reason)

    return result


async def run_extraction(
    document_text: str,
    *,
    filename: str | None = None,
    custom_instructions: str | None = None,
    special_instructions: str | None = None,   # Enhancement 1: persistent special instructions
    chunk_index: int | None = None,
    chunk_total: int | None = None,
) -> LLMExtractionResult:
    """
    Run the structured data extraction LLM call for a single chunk.

    Args:
        document_text:        Text content to extract from (one chunk or full doc).
        filename:             Original filename — used for group_code hint.
        custom_instructions:  Free-text instructions from the API caller (per-request).
        special_instructions: Persistent instructions loaded from the local .txt file.
                              Injected into the system prompt on every call.
        chunk_index:          0-based chunk index (None if not chunking).
        chunk_total:          Total chunk count (None if not chunking).

    Retry logic lives in pipeline.py; this function performs exactly one
    LLM call + parse cycle per invocation.

    Raises:
        LLMCallFailedError on LLM or parse failure.
    """
    is_chunked = chunk_total is not None and chunk_total > 1
    if is_chunked:
        logger.info(
            "Running extraction for chunk %d/%d | filename='%s'",
            (chunk_index or 0) + 1, chunk_total, filename or "—",
        )
    else:
        logger.info("Running structured data extraction LLM call | filename='%s'", filename or "—")

    settings = get_settings()

    # Build the dynamic system prompt with filename + custom instructions + chunk context.
    # build_extraction_prompt now returns (prompt_str, field_overrides_dict).
    # field_overrides are values the caller explicitly stated (e.g. "group_code is GP1463")
    # — we pass them to call_llm so they can be injected into the USER message too.
    system_prompt, field_overrides = build_extraction_prompt(
        filename=filename,
        custom_instructions=custom_instructions,
        special_instructions=special_instructions,  # Enhancement 1
        chunk_index=chunk_index,
        chunk_total=chunk_total,
    )

    call_label = (
        f"data_extraction[chunk={chunk_index + 1}/{chunk_total}]"
        if is_chunked else "data_extraction"
    )

    raw_response = await call_llm(
        system_prompt=system_prompt,
        user_content=document_text,
        temperature=0.0,
        max_tokens=settings.llm_extraction_max_tokens,
        call_label=call_label,
        field_overrides=field_overrides,
        output_schema=EXTRACTION_SCHEMA,        # Structured Outputs: extraction schema
    )

    parsed = await safe_parse_json(raw_response, original_text=document_text)

    # Parse confidence_breakdown separately before constructing the model.
    # We keep it attached to the result so pipeline.py can surface it in the
    # API response — this is the primary way callers learn WHY a score is low.
    raw_breakdown = parsed.pop("confidence_breakdown", None)

    try:
        result = LLMExtractionResult(**parsed)
        if raw_breakdown and isinstance(raw_breakdown, dict):
            from app.models.schemas import ConfidenceBreakdown
            try:
                result.confidence_breakdown = ConfidenceBreakdown(**raw_breakdown)
                if _is_dev := __import__("app.llm.openai_client", fromlist=["_is_dev"])._is_dev():
                    import json as _json
                    print(f"[DEBUG] CONFIDENCE BREAKDOWN:\n{_json.dumps(raw_breakdown, indent=2)}")
            except Exception as bd_exc:
                logger.warning("Could not parse confidence_breakdown: %s", bd_exc)
    except Exception as exc:
        logger.warning("LLM extraction response failed model parsing: %s", exc)
        raise LLMCallFailedError(f"Extraction response parse error: {exc}") from exc

    # Log only metadata — never field values (PII risk)
    logger.info(
        "Extraction complete: %d records, confidence=%.2f",
        len(result.records),
        result.confidence,
    )
    return result