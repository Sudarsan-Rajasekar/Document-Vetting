"""
app/llm/openai_client.py
─────────────────────────
OpenAI async client migrated from Chat Completions to the Responses API
with Structured Outputs.

WHY:
  Chat Completions + response_format={"type":"json_object"} has no schema
  guarantee — the model can return missing fields, wrong types, or truncated
  JSON. This required safe_parse_json(), call_llm_fix_json(), and a 3-stage
  repair pipeline to get a usable dict.

  The Responses API with text.format={"type":"json_schema"} enforces the
  schema at the API level. The response is always a valid, fully-structured
  dict — no repair logic needed.

WHAT CHANGED vs Chat Completions:
  REMOVED  safe_parse_json() (3-stage repair), call_llm_fix_json(),
           _clean_json_string(), _is_truncated(), _log_debug_parsed().
  ADDED    SECURITY_SCHEMA and EXTRACTION_SCHEMA (inlined JSON Schema dicts).
           call_llm() now calls client.responses.create(), returns dict.
           parse_structured_output() reads response.output_text.
           safe_parse_json() kept as a pass-through shim for llm_service.py.
  UNCHANGED Tenacity retry + RetryError fix, DEV logging, field_overrides.

REQUIRES: openai >= 1.66.0
"""

import json
import logging
import time
from typing import Any

from openai import AsyncOpenAI, APITimeoutError, APIConnectionError, RateLimitError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
    RetryError,
)

from app.core.config import get_settings
from app.core.exceptions import LLMCallFailedError
from app.core.logging import get_logger

logger = get_logger(__name__)


# ── Client singleton ───────────────────────────────────────────────────────

_client: AsyncOpenAI | None = None


def get_openai_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
    return _client


# ══════════════════════════════════════════════════════════════════════════
# JSON Schemas for Structured Outputs (strict mode)
#
# Rules:
#   Every object needs "additionalProperties": false
#   Every field must be in "required"
#   No $ref / $defs — fully inlined
# ══════════════════════════════════════════════════════════════════════════

# Schema constants are raw JSON Schema objects only.
# The name and strict flag are set in the text.format block inside call_llm(),
# not here — that is what the Responses API expects.
SECURITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_malicious":       {"type": "boolean"},
        "malicious_reason":   {"type": "string"},
        "is_payment_related": {"type": "boolean"},
        "payment_confidence": {"type": "number"},
    },
    "required": [
        "is_malicious", "malicious_reason",
        "is_payment_related", "payment_confidence",
    ],
    "additionalProperties": False,
}


EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "group_code": {"type": "string"},
        "bill_date":  {"type": "string"},
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "policy_number": {"type": "string"},
                    "first_name":    {"type": "string"},
                    "last_name":     {"type": "string"},
                    "amount":        {"type": "string"},
                },
                "required": ["policy_number", "first_name", "last_name", "amount"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "number"},
        "confidence_breakdown": {
            "type": "object",
            "properties": {
                "completeness":  {"type": "number"},
                "consistency":   {"type": "number"},
                "clarity":       {"type": "number"},
                "record_count":  {"type": "number"},
                "notes":         {"type": "string"},
            },
            "required": [
                "completeness", "consistency",
                "clarity", "record_count", "notes",
            ],
            "additionalProperties": False,
        },
    },
    "required": [
        "group_code", "bill_date", "records",
        "confidence", "confidence_breakdown",
    ],
    "additionalProperties": False,
}

# Human-readable name for each schema — injected into text.format at call time
_SCHEMA_NAME_MAP: dict[int, str] = {}  # populated below after objects are defined


def _schema_name(schema: dict[str, Any]) -> str:
    """Return the human-readable name for a schema dict (for text.format.name)."""
    return {id(SECURITY_SCHEMA): "security_and_classification"}.get(
        id(schema), "extraction_result"
    )



# ── Dev helpers ────────────────────────────────────────────────────────────

def _is_dev() -> bool:
    return get_settings().app_env == "development"


def _print_raw_output(raw: str, call_label: str = "") -> None:
    if not _is_dev():
        return
    label = f" [{call_label}]" if call_label else ""
    print(f"\n{chr(61)*60}")
    print(f"RAW MODEL OUTPUT START{label}")
    print(f"{chr(61)*60}")
    print(raw)
    print(f"{chr(61)*60}")
    print(f"RAW MODEL OUTPUT END{label}")
    print(f"{chr(61)*60}\n")


def _print_parsed_output(parsed: dict[str, Any]) -> None:
    if not _is_dev():
        return
    try:
        print(f"[DEBUG] PARSED OUTPUT:\n{json.dumps(parsed, indent=2, ensure_ascii=False)}")
    except Exception:
        print(f"[DEBUG] PARSED OUTPUT (repr): {parsed!r}")


def _log_timer(label: str, elapsed_sec: float) -> None:
    print(f"[TIMER] {label}={elapsed_sec:.3f}")
    logger.debug("[TIMER] %s=%.3f sec", label, elapsed_sec)


def _log_debug_input(user_content: str, attempt: int) -> None:
    if not _is_dev():
        return
    preview = user_content[:500].replace("\n", " ")
    print(f"[DEBUG] LLM INPUT | attempt={attempt} | length={len(user_content)} chars")
    print(f"[DEBUG] INPUT PREVIEW (first 500 chars): {preview}")


# ── Retry factory ──────────────────────────────────────────────────────────

def _build_retry():
    settings = get_settings()
    return retry(
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(
            multiplier=settings.llm_retry_base_delay,
            min=settings.llm_retry_base_delay,
            max=120,
        ),
        retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=False,
    )


# ── Structured output parser ───────────────────────────────────────────────

def parse_structured_output(response: Any, call_label: str = "") -> dict[str, Any]:
    """
    Read the parsed dict from a Responses API structured output response.

    The API guarantees schema conformance, so this is just response.output_text
    → json.loads(). Raises LLMCallFailedError only on model refusal or an
    unexpected response format (should never happen in strict mode).
    """
    try:
        output_item = response.output[0]
        if hasattr(output_item, "type") and output_item.type == "refusal":
            refusal_msg = getattr(output_item, "refusal", "Model refused to respond.")
            logger.warning("Model refusal in call [%s]: %s", call_label, refusal_msg)
            raise LLMCallFailedError(f"Model refused: {refusal_msg}")

        raw_text: str = response.output_text

        if _is_dev():
            _print_raw_output(raw_text, call_label)

        parsed = json.loads(raw_text)
        _print_parsed_output(parsed)
        return parsed

    except LLMCallFailedError:
        raise
    except (json.JSONDecodeError, IndexError, AttributeError) as exc:
        raw_preview = getattr(response, "output_text", repr(response))[:200]
        logger.error(
            "Unexpected parse failure in structured output [%s]: %s | raw: %s",
            call_label, exc, raw_preview,
        )
        raise LLMCallFailedError(
            f"Structured output parse failed ({type(exc).__name__}): {exc}"
        ) from exc


# ── Core call function ─────────────────────────────────────────────────────

async def call_llm_openai(
    system_prompt: str,
    user_content: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 1500,
    call_label: str = "",
    field_overrides: dict[str, str] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Make one Responses API call with Structured Outputs.

    Args:
        system_prompt:  Trusted instructions (maps to `instructions`).
        user_content:   Document text (wrapped in delimiters, maps to `input`).
        temperature:    Sampling temperature.
        max_tokens:     Max output tokens (maps to `max_output_tokens`).
        call_label:     Label for [TIMER] and debug logs.
        field_overrides: Explicit field=value pairs injected into user message.
        output_schema:  JSON Schema dict. Defaults to EXTRACTION_SCHEMA.
                        Pass SECURITY_SCHEMA for the security/classification call.

    Returns:
        Parsed dict guaranteed to match output_schema.

    Raises:
        LLMCallFailedError after all retries exhausted, or on model refusal.
    """
    settings = get_settings()
    client = get_openai_client()

    if output_schema is None:
        output_schema = EXTRACTION_SCHEMA

    # ── Field-override reinforcement suffix ───────────────────────────────
    if field_overrides:
        override_lines = "\n".join(
            f"  - {k} MUST be exactly: {v}" for k, v in field_overrides.items()
        )
        override_suffix = (
            "\n\n=== MANDATORY FIELD OVERRIDES ==="
            "\nThe following values have been EXPLICITLY provided by the caller."
            "\nYou MUST use these exact values in your JSON output."
            "\nDo NOT use NA. Do NOT search the document for a different value."
            f"\n{override_lines}"
            "\n=== END MANDATORY FIELD OVERRIDES ==="
        )
        if _is_dev():
            print(f"[DEBUG] Injecting field overrides: {field_overrides}")
    else:
        override_suffix = ""

    # ── Build input string ─────────────────────────────────────────────────
    user_input = (
        "=== DOCUMENT START ===\n"
        f"{user_content}\n"
        "=== DOCUMENT END ===\n\n"
        "Now process the document above according to the instructions."
        f"{override_suffix}"
    )

    retrier = _build_retry()
    attempt_counter = 0
    timer_label = f"openai_api_call_sec[{call_label}]" if call_label else "openai_api_call_sec"

    @retrier
    async def _attempt():
        nonlocal attempt_counter
        attempt_counter += 1
        _log_debug_input(user_content, attempt_counter)
        if _is_dev() and attempt_counter > 1:
            print(f"[DEBUG] RETRY ATTEMPT {attempt_counter} | label=\'{call_label}\'")

        t0 = time.monotonic()
        response = await client.responses.create(
            model=settings.openai_model,
            instructions=system_prompt,
            input=user_input,
            temperature=temperature,
            max_output_tokens=max_tokens,
            text={
                "format": {
                    "type": "json_schema",
                    "name": _schema_name(output_schema),   # required by Responses API
                    "schema": output_schema,               # raw JSON Schema object
                    "strict": True,                        # strict mode: schema fully enforced
                }
            },
        )
        elapsed_sec = time.monotonic() - t0
        _log_timer(timer_label, elapsed_sec)
        return response

    try:
        response = await _attempt()
        logger.info(
            "LLM call succeeded (model=%s, label=%s, attempts=%d)",
            settings.openai_model, call_label or "\u2014", attempt_counter,
        )
        return parse_structured_output(response, call_label)

    except RetryError as retry_err:
        original = retry_err.last_attempt.exception()
        original_type = type(original).__name__ if original else "unknown"
        original_msg  = str(original) if original else str(retry_err)
        logger.error(
            "LLM call failed after %d retries | label=\'%s\' | %s: %s",
            attempt_counter, call_label or "\u2014", original_type, original_msg,
        )
        if _is_dev():
            print(
                f"[DEBUG] RetryError after {attempt_counter} attempts | "
                f"label=\'{call_label}\' | cause={original_type}: {original_msg}"
            )
        raise LLMCallFailedError(
            f"LLM call failed after {attempt_counter} retries "
            f"({original_type}): {original_msg}"
        ) from retry_err

    except LLMCallFailedError:
        raise

    except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
        logger.error("LLM call failed: %s", type(exc).__name__)
        raise LLMCallFailedError(str(exc)) from exc

    except Exception as exc:
        logger.error("Unexpected LLM error: %s \u2014 %s", type(exc).__name__, exc)
        raise LLMCallFailedError(f"Unexpected error ({type(exc).__name__}): {exc}") from exc


# ══════════════════════════════════════════════════════════════════════════
# Backward-compatibility shim
#
# llm_service.py calls safe_parse_json(raw_response) where raw_response
# was previously a string. Now call_llm() returns a dict directly.
# This shim makes safe_parse_json() a no-op for dicts, so llm_service.py
# needs no changes.
# ══════════════════════════════════════════════════════════════════════════

async def safe_parse_json(
    raw: "dict[str, Any] | str",
    *,
    allow_llm_repair: bool = True,
    original_text: str | None = None,
) -> dict[str, Any]:
    """
    Backward-compatibility shim for llm_service.py.

    With Structured Outputs, call_llm() already returns a parsed dict.
    This function simply passes it through. The string fallback is kept
    for safety in case a non-standard call path sends a raw string.
    """
    if isinstance(raw, dict):
        if _is_dev():
            print("[DEBUG] safe_parse_json: dict from Structured Outputs — pass-through.")
        return raw

    logger.warning(
        "safe_parse_json received a string — expected dict from Structured Outputs. "
        "Falling back to json.loads(). Check the call path."
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMCallFailedError(f"safe_parse_json string fallback failed: {exc}") from exc

# Backward-compatibility alias — router imports call_llm_openai directly.
# Any legacy code that imported call_llm from this module still works.
call_llm = call_llm_openai