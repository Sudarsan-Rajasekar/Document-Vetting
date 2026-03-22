"""
app/llm/gemini_client.py
-------------------------
LLM client for Google Gemini API.

Uses the openai Python package pointed at Google's OpenAI-compatible endpoint:
    https://generativelanguage.googleapis.com/v1beta/openai/

This avoids adding a google-generativeai dependency. The interface is
identical to call_llm_openai() and call_llm_ollama(), so llm_router.py
can call any of them with the same arguments.

Supported models (set GEMINI_MODEL in .env):
    gemini-1.5-flash   (fast, cheap — recommended default)
    gemini-1.5-pro     (more capable, slower)
    gemini-2.0-flash   (latest as of 2025)

Setup:
    1. Get an API key at https://aistudio.google.com/app/apikey
    2. Set in .env:  LLM_PROVIDER=gemini
                     GEMINI_API_KEY=your_key_here
                     GEMINI_MODEL=gemini-1.5-flash

Structured output note:
    Gemini's OpenAI-compatible endpoint supports response_schema via
    the extra_body parameter. We pass the JSON schema there for best
    results. If the model does not honour it, we fall back to json_object
    mode + prompt-based schema injection (same as Ollama).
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
from app.llm.openai_client import (
    SECURITY_SCHEMA,
    EXTRACTION_SCHEMA,
    _is_dev,
    _print_raw_output,
    _print_parsed_output,
    _log_timer,
    _log_debug_input,
)
from app.llm.ollama_client import _schema_as_prompt_hint   # reuse schema hint builder

logger = get_logger(__name__)

# Google's OpenAI-compatible base URL
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


# -- Gemini client singleton -------------------------------------------------

_gemini_client: AsyncOpenAI | None = None


def get_gemini_client() -> AsyncOpenAI:
    """
    Return a singleton AsyncOpenAI client pointed at Google Gemini's
    OpenAI-compatible endpoint.
    """
    global _gemini_client
    if _gemini_client is None:
        settings = get_settings()
        if not settings.gemini_api_key:
            raise LLMCallFailedError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        _gemini_client = AsyncOpenAI(
            base_url=_GEMINI_BASE_URL,
            api_key=settings.gemini_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
    return _gemini_client


# -- Retry factory ------------------------------------------------------------

def _build_retry_gemini():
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


# -- Response parser ----------------------------------------------------------

def _parse_gemini_response(raw_text: str, call_label: str = "") -> dict[str, Any]:
    """Parse Gemini's text response, stripping markdown fences if present."""
    if _is_dev():
        _print_raw_output(raw_text, call_label)

    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        parsed = json.loads(text)
        _print_parsed_output(parsed)
        return parsed
    except json.JSONDecodeError as exc:
        logger.error(
            "Gemini response JSON parse failed [%s]: %s | raw: %.200s",
            call_label, exc, raw_text,
        )
        raise LLMCallFailedError(
            f"Gemini response could not be parsed as JSON: {exc}"
        ) from exc


# -- Core call function -------------------------------------------------------

async def call_llm_gemini(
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
    Make one chat completion call to Google Gemini.

    Interface is identical to call_llm_openai() and call_llm_ollama().

    Returns:
        Parsed dict from the model response.

    Raises:
        LLMCallFailedError after all retries exhausted, or on parse failure.
    """
    settings = get_settings()
    client = get_gemini_client()

    if output_schema is None:
        output_schema = EXTRACTION_SCHEMA

    # Inject schema shape as a prompt hint for reliability
    schema_hint = _schema_as_prompt_hint(output_schema)
    full_system_prompt = f"{system_prompt}\n\n{schema_hint}"

    # Field-override reinforcement suffix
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
    else:
        override_suffix = ""

    user_input = (
        "=== DOCUMENT START ===\n"
        f"{user_content}\n"
        "=== DOCUMENT END ===\n\n"
        "Now process the document above according to the instructions."
        f"{override_suffix}"
    )

    retrier = _build_retry_gemini()
    attempt_counter = 0
    timer_label = f"gemini_api_call_sec[{call_label}]" if call_label else "gemini_api_call_sec"

    @retrier
    async def _attempt():
        nonlocal attempt_counter
        attempt_counter += 1
        _log_debug_input(user_content, attempt_counter)
        if _is_dev() and attempt_counter > 1:
            print(f"[DEBUG] GEMINI RETRY ATTEMPT {attempt_counter} | label='{call_label}'")

        t0 = time.monotonic()
        response = await client.chat.completions.create(
            model=settings.gemini_model,
            messages=[
                {"role": "system", "content": full_system_prompt},
                {"role": "user",   "content": user_input},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        elapsed_sec = time.monotonic() - t0
        _log_timer(timer_label, elapsed_sec)
        return response

    try:
        response = await _attempt()
        raw_text = response.choices[0].message.content or ""
        logger.info(
            "Gemini call succeeded (model=%s, label=%s, attempts=%d)",
            settings.gemini_model, call_label or "-", attempt_counter,
        )
        return _parse_gemini_response(raw_text, call_label)

    except RetryError as retry_err:
        original = retry_err.last_attempt.exception()
        original_type = type(original).__name__ if original else "unknown"
        original_msg  = str(original) if original else str(retry_err)
        logger.error(
            "Gemini call failed after %d retries | label='%s' | %s: %s",
            attempt_counter, call_label or "-", original_type, original_msg,
        )
        raise LLMCallFailedError(
            f"Gemini call failed after {attempt_counter} retries "
            f"({original_type}): {original_msg}"
        ) from retry_err

    except LLMCallFailedError:
        raise

    except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
        logger.error("Gemini call failed: %s", type(exc).__name__)
        raise LLMCallFailedError(str(exc)) from exc

    except Exception as exc:
        logger.error("Unexpected Gemini error: %s - %s", type(exc).__name__, exc)
        raise LLMCallFailedError(f"Unexpected Gemini error ({type(exc).__name__}): {exc}") from exc