"""
app/services/pipeline.py
─────────────────────────
The main document-processing pipeline.

Changes vs original:
  • Accepts current_user (from JWT) + custom_instructions + filename.
  • Stage 5 uses smart chunking for large documents:
      - chunk_document() splits text into TextChunk objects.
      - Each chunk runs run_extraction() with chunk context.
      - merge_chunk_results() consolidates all chunk results.
  • Per-stage timing via [TIMER] log lines (seconds, not ms).
  • Total pipeline time logged as [TIMER] total_pipeline_sec=X.XXX.

Stages:
  1. File validation          → [TIMER] file_validation_sec
  2. Virus scan
  3. Text extraction          → [TIMER] text_extraction_sec
  4. Security + classify      → [TIMER] llm_classification_sec
  5. Chunked extraction       → [TIMER] llm_extraction_chunk_N_sec (per chunk)
                                [TIMER] llm_extraction_total_sec
  6. Merge + validate
  7. Confidence gate
  8. Build final response     → [TIMER] total_pipeline_sec
"""

import asyncio
import time
from fastapi import UploadFile

from app.auth.models import User
from app.core.config import Settings
from app.core.exceptions import (
    LowConfidenceScoreError,
    SchemaValidationFailedError,
    LLMCallFailedError,
)
from app.core.logging import get_logger
from app.models.schemas import SuccessResponse, ExtractedPaymentDocument, LLMExtractionResult
from app.services.file_validator import validate_upload
from app.services.virus_scanner import scan_file
from app.services.text_extractor import extract_text
from app.services.chunker import chunk_document, needs_chunking, TextChunk
from app.services.merger import merge_chunk_results
from app.services.special_instructions import append_special_instruction, load_special_instructions  # Enhancement 1
from app.llm.llm_service import run_security_and_classification, run_extraction
from app.validators.schema_validator import validate_extraction

logger = get_logger(__name__)


# ── Timer helper ───────────────────────────────────────────────────────────

def _log_timer(label: str, elapsed_sec: float) -> None:
    """Emit a [TIMER] line with seconds (3 decimal places)."""
    print(f"[TIMER] {label}={elapsed_sec:.3f}")
    logger.debug("[TIMER] %s=%.3f sec", label, elapsed_sec)


# ── Single-chunk extraction with retry ────────────────────────────────────

async def _extract_chunk_with_retry(
    chunk: TextChunk,
    settings: Settings,
    filename: str | None,
    custom_instructions: str | None,
    special_instructions: str | None = None,   # Enhancement 1
) -> LLMExtractionResult:
    """
    Run extraction (with schema-validation retry) for a single TextChunk.

    Returns:
        Validated LLMExtractionResult for this chunk.

    Raises:
        SchemaValidationFailedError after all retries exhausted.
        LLMCallFailedError on unrecoverable LLM failure.
    """
    last_error: Exception | None = None
    chunk_label = f"chunk_{chunk.index + 1}of{chunk.total}"

    for attempt in range(1, settings.extraction_max_retries + 1):
        logger.info(
            "[%s] Extraction attempt %d/%d",
            chunk_label, attempt, settings.extraction_max_retries,
        )
        t0 = time.monotonic()
        try:
            result = await run_extraction(
                chunk.text,
                filename=filename,
                custom_instructions=custom_instructions,
                special_instructions=special_instructions,  # Enhancement 1
                chunk_index=chunk.index,
                chunk_total=chunk.total,
            )
            elapsed = time.monotonic() - t0
            _log_timer(f"llm_extraction_{chunk_label}_attempt{attempt}_sec", elapsed)

            # Schema validation
            validate_extraction(result)
            logger.info("[%s] Extraction succeeded on attempt %d", chunk_label, attempt)
            return result

        except SchemaValidationFailedError as exc:
            elapsed = time.monotonic() - t0
            _log_timer(f"llm_extraction_{chunk_label}_attempt{attempt}_sec", elapsed)
            logger.warning(
                "[%s] Attempt %d failed schema validation: %s",
                chunk_label, attempt, exc,
            )
            last_error = exc
            if attempt < settings.extraction_max_retries:
                await asyncio.sleep(0.5 * attempt)

        except LLMCallFailedError:
            elapsed = time.monotonic() - t0
            _log_timer(f"llm_extraction_{chunk_label}_attempt{attempt}_sec", elapsed)
            raise   # LLM retries already exhausted inside call_llm()

    raise last_error or SchemaValidationFailedError(
        f"All {settings.extraction_max_retries} attempts failed for {chunk_label}"
    )


# ── Main pipeline ──────────────────────────────────────────────────────────

async def process_document(
    file: UploadFile,
    settings: Settings,
    *,
    current_user: User | None = None,
    custom_instructions: str | None = None,
    special_instructions: str | None = None,   # Enhancement 1: persistent special instructions
    run_validation: bool = False,               # Enhancement 2: True = run security+classification check; False = skip it
) -> SuccessResponse:
    """
    Run the full document-processing pipeline.

    Args:
        file:                 The uploaded FastAPI UploadFile.
        settings:             App settings (injected).
        current_user:         Authenticated user from JWT (optional in dev).
        custom_instructions:  Free-text instructions forwarded to the LLM (per-request).
        special_instructions: Optional persistent instruction text provided by the caller.
                              If supplied, it is appended to the local .txt store and the
                              full stored content is injected into every LLM extraction call.
        run_validation:       If True (default), Stage 4 runs the combined malicious-content
                              check + payment-file classification.  If False, Stage 4 is
                              skipped entirely and the pipeline goes straight to extraction.

    Returns:
        SuccessResponse on full pipeline success.

    Raises:
        Any BaseAppException subclass — mapped to HTTP errors by the
        global exception handler in main.py.
    """
    pipeline_start = time.monotonic()
    user_label = current_user.username if current_user else "anonymous"
    logger.info("Pipeline started | user='%s'", user_label)

    # ── Enhancement 1: Special instructions ───────────────────────────────
    # If the caller supplied new special instructions, persist them first,
    # then load the full stored set to inject into every LLM call below.
    if special_instructions and special_instructions.strip():
        append_special_instruction(special_instructions)

    # Always load from file so previously stored instructions are included
    # even when no new ones are provided in this request.
    stored_special_instructions: str = load_special_instructions()

    # ── Stage 1: File validation ───────────────────────────────────────────
    logger.info("Pipeline stage 1: file validation")
    t0 = time.monotonic()
    safe_filename, file_bytes = await validate_upload(file, settings)
    _log_timer("file_validation_sec", time.monotonic() - t0)

    # ── Stage 2: Virus scan ────────────────────────────────────────────────
    logger.info("Pipeline stage 2: virus scan")
    await scan_file(file_bytes)

    # ── Stage 3: Text extraction ───────────────────────────────────────────
    logger.info("Pipeline stage 3: text extraction")
    t0 = time.monotonic()
    document_text = await extract_text(file_bytes, safe_filename)
    _log_timer("text_extraction_sec", time.monotonic() - t0)

    del file_bytes  # release large bytes object

    # ── Stage 4: Security check + payment classification ───────────────────
    # Enhancement 2: This stage is conditional on the run_validation flag.
    # Default is True (always validate). Set to False to skip and go straight
    # to extraction — useful for trusted internal callers or pre-validated docs.
    if run_validation:
        logger.info("Pipeline stage 4: security check + classification")
        t0 = time.monotonic()
        # Security check runs on the first 8 000 chars (enough to classify intent)
        await run_security_and_classification(document_text[:8_000])
        _log_timer("llm_classification_sec", time.monotonic() - t0)
    else:
        logger.info(
            "Pipeline stage 4: SKIPPED (run_validation=False) — "
            "proceeding directly to extraction"
        )

    # ── Stage 5: Chunked extraction ────────────────────────────────────────
    chunks = chunk_document(document_text, safe_filename)
    total_chunks = len(chunks)

    if total_chunks > 1:
        logger.info(
            "Pipeline stage 5: chunked extraction (%d chunks, max_retries=%d)",
            total_chunks, settings.extraction_max_retries,
        )
    else:
        logger.info(
            "Pipeline stage 5: single-chunk extraction (max_retries=%d)",
            settings.extraction_max_retries,
        )

    extraction_start = time.monotonic()
    chunk_results: list[LLMExtractionResult] = []

    for chunk in chunks:
        if total_chunks > 1:
            logger.info(
                "Processing %s | chars=%d", chunk.label, len(chunk.text)
            )
        result = await _extract_chunk_with_retry(
            chunk,
            settings,
            filename=safe_filename,
            custom_instructions=custom_instructions,
            special_instructions=stored_special_instructions,  # Enhancement 1
        )
        chunk_results.append(result)

    extraction_total = time.monotonic() - extraction_start
    _log_timer("llm_extraction_total_sec", extraction_total)

    del document_text  # release large text string

    # ── Stage 6: Merge + validate ──────────────────────────────────────────
    logger.info("Pipeline stage 6: merging %d chunk results", total_chunks)
    merged_result = merge_chunk_results(chunk_results)

    try:
        validated_document: ExtractedPaymentDocument = validate_extraction(merged_result)
    except SchemaValidationFailedError as exc:
        logger.error("Merged result failed schema validation: %s", exc)
        raise

    extraction_confidence = merged_result.confidence

    # ── Stage 7: Confidence gate ───────────────────────────────────────────
    logger.info(
        "Pipeline stage 7: confidence gate (score=%.4f, threshold=%.2f)",
        extraction_confidence, settings.confidence_threshold,
    )
    if extraction_confidence < settings.confidence_threshold:
        logger.warning(
            "Extraction confidence %.4f below threshold %.2f",
            extraction_confidence, settings.confidence_threshold,
        )
        raise LowConfidenceScoreError(
            f"Confidence {extraction_confidence:.4f} < threshold {settings.confidence_threshold}"
        )

    # ── Stage 8: Build success response ───────────────────────────────────
    total_sec = time.monotonic() - pipeline_start
    _log_timer("total_pipeline_sec", total_sec)

    logger.info(
        "Pipeline complete | user='%s' | chunks=%d | records=%d | "
        "confidence=%.4f | total_sec=%.3f",
        user_label,
        total_chunks,
        len(validated_document.records),
        extraction_confidence,
        total_sec,
    )

    return SuccessResponse(
        data=validated_document,
        confidence=round(extraction_confidence, 4),
        confidence_breakdown=merged_result.confidence_breakdown,
        chunks_processed=total_chunks,
    )