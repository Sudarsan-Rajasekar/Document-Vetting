"""
app/llm/ollama_client.py
-------------------------
LLM client for locally-hosted models via Ollama.

Ollama exposes an OpenAI-compatible /v1/chat/completions endpoint, so we
reuse the AsyncOpenAI client pointed at localhost instead of api.openai.com.
This means the same retry logic, timeout handling, and JSON parsing all work
unchanged -- we just swap the base_url and api_key.

Supported models (set OLLAMA_MODEL in .env):
    llama3, llama3.1, llama3.2
    mistral, mistral-nemo
    phi3, phi3.5
    gemma2
    qwen2.5
    deepseek-r1
    ... any model pulled via: ollama pull <model_name>

How to run Ollama locally:
    1. Install: https://ollama.com/download
    2. Pull a model: ollama pull llama3
    3. Start server: ollama serve   (runs on http://localhost:11434)
    4. Set in .env:  LLM_PROVIDER=ollama
                     OLLAMA_MODEL=llama3

Structured output note:
    Ollama supports JSON mode via "response_format": {"type": "json_object"}
    but does NOT support full JSON Schema enforcement (strict mode) like
    OpenAI's Structured Outputs API. We therefore:
      - Set response_format to json_object (ensures valid JSON is returned)
      - Instruct the model to match the schema via the system prompt
      - Parse and validate the response ourselves in safe_parse_json_ollama()
    This means Ollama responses may occasionally miss fields -- the existing
    SchemaValidationFailedError + retry logic in pipeline.py handles this.
"""

import json
import logging
import time
from typing import Any

from openai import AsyncOpenAI, APITimeoutError, APIConnectionError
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
# Re-use schema constants and dev helpers from openai_client
from app.llm.openai_client import (
    SECURITY_SCHEMA,
    EXTRACTION_SCHEMA,
    _is_dev,
    _print_raw_output,
    _print_parsed_output,
    _log_timer,
    _log_debug_input,
)

logger = get_logger(__name__)


# -- Ollama client singleton --------------------------------------------------

_ollama_client: AsyncOpenAI | None = None


def get_ollama_client() -> AsyncOpenAI:
    """
    Return a singleton AsyncOpenAI client pointed at the local Ollama server.

    Ollama's OpenAI-compatible endpoint is at:
        http://localhost:11434/v1

    The api_key value is ignored by Ollama but required by the AsyncOpenAI
    constructor -- we pass a placeholder string.
    """
    global _ollama_client
    if _ollama_client is None:
        settings = get_settings()
        _ollama_client = AsyncOpenAI(
            base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
            api_key="ollama",          # required by constructor, ignored by Ollama
            timeout=settings.llm_timeout_seconds,
            max_retries=0,             # tenacity handles retries
        )
    return _ollama_client


# -- Schema injector ----------------------------------------------------------

def _schema_as_prompt_hint(schema: dict[str, Any]) -> str:
    """
    Convert a JSON Schema dict into a compact prompt instruction.

    Ollama cannot enforce a schema at the API level, so we inject the
    required field names into the system prompt so the model knows what
    shape to return.
    """
    props = schema.get("properties", {})
    required = schema.get("required", list(props.keys()))

    lines = ["You MUST return a JSON object with EXACTLY these top-level fields:"]
    for field in required:
        field_schema = props.get(field, {})
        field_type = field_schema.get("type", "any")
        lines.append(f'  "{field}": {field_type}')

    # Handle nested records array for the extraction schema
    if "records" in props:
        record_props = props["records"].get("items", {}).get("properties", {})
        if record_props:
            lines.append('Each item in "records" must have:')
            for k, v in record_props.items():
                lines.append(f'  "{k}": {v.get("type","any")}')

    lines.append("Return ONLY the JSON object. No explanation. No markdown.")
    return "\n".join(lines)


# -- Retry factory ------------------------------------------------------------

def _build_retry_ollama():
    settings = get_settings()
    return retry(
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(
            multiplier=settings.llm_retry_base_delay,
            min=settings.llm_retry_base_delay,
            max=120,
        ),
        retry=retry_if_exception_type((APITimeoutError, APIConnectionError)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=False,
    )


# -- Response parser ----------------------------------------------------------

def _parse_ollama_response(raw_text: str, call_label: str = "") -> dict[str, Any]:
    """
    Parse the raw text response from Ollama into a dict.

    Ollama with json_object mode returns valid JSON but may wrap it in
    markdown code fences. We strip those before parsing.
    """
    if _is_dev():
        _print_raw_output(raw_text, call_label)

    # Strip markdown code fences if present (```json ... ```)
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # Remove first line (```json or ```) and last line (```)
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        parsed = json.loads(text)
        _print_parsed_output(parsed)
        return parsed
    except json.JSONDecodeError as exc:
        logger.error(
            "Ollama response JSON parse failed [%s]: %s | raw: %.200s",
            call_label, exc, raw_text,
        )
        raise LLMCallFailedError(
            f"Ollama response could not be parsed as JSON: {exc}"
        ) from exc


# -- Core call function -------------------------------------------------------

async def call_llm_ollama(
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
    Make one chat completion call to a locally-running Ollama model.

    Interface is identical to call_llm_openai() so llm_router.py can call
    either function with the same arguments.

    Args:
        system_prompt:   Trusted instructions.
        user_content:    Document text to process.
        temperature:     Sampling temperature (0.0 = deterministic).
        max_tokens:      Max tokens in the response.
        call_label:      Label for TIMER and debug logs.
        field_overrides: Explicit field=value pairs injected into user message.
        output_schema:   JSON Schema dict (used as a prompt hint, not enforced).

    Returns:
        Parsed dict from the model response.

    Raises:
        LLMCallFailedError after all retries exhausted, or on parse failure.
    """
    settings = get_settings()
    client = get_ollama_client()

    if output_schema is None:
        output_schema = EXTRACTION_SCHEMA

    # Inject schema shape into system prompt (Ollama cannot enforce it natively)
    schema_hint = _schema_as_prompt_hint(output_schema)
    full_system_prompt = f"{system_prompt}\n\n{schema_hint}"

    # Field-override reinforcement suffix (same as OpenAI client)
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
            print(f"[DEBUG] Ollama injecting field overrides: {field_overrides}")
    else:
        override_suffix = ""

    user_input = (
        "=== DOCUMENT START ===\n"
        f"{user_content}\n"
        "=== DOCUMENT END ===\n\n"
        "Now process the document above according to the instructions."
        f"{override_suffix}"
    )

    retrier = _build_retry_ollama()
    attempt_counter = 0
    timer_label = f"ollama_api_call_sec[{call_label}]" if call_label else "ollama_api_call_sec"

    @retrier
    async def _attempt():
        nonlocal attempt_counter
        attempt_counter += 1
        _log_debug_input(user_content, attempt_counter)
        if _is_dev() and attempt_counter > 1:
            print(f"[DEBUG] OLLAMA RETRY ATTEMPT {attempt_counter} | label='{call_label}'")

        t0 = time.monotonic()
        response = await client.chat.completions.create(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": full_system_prompt},
                {"role": "user",   "content": user_input},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},  # ensures valid JSON output
        )
        elapsed_sec = time.monotonic() - t0
        _log_timer(timer_label, elapsed_sec)
        return response

    try:
        response = await _attempt()
        raw_text = response.choices[0].message.content or ""
        logger.info(
            "Ollama call succeeded (model=%s, label=%s, attempts=%d)",
            settings.ollama_model, call_label or "-", attempt_counter,
        )
        return _parse_ollama_response(raw_text, call_label)

    except RetryError as retry_err:
        original = retry_err.last_attempt.exception()
        original_type = type(original).__name__ if original else "unknown"
        original_msg  = str(original) if original else str(retry_err)
        logger.error(
            "Ollama call failed after %d retries | label='%s' | %s: %s",
            attempt_counter, call_label or "-", original_type, original_msg,
        )
        raise LLMCallFailedError(
            f"Ollama call failed after {attempt_counter} retries "
            f"({original_type}): {original_msg}"
        ) from retry_err

    except LLMCallFailedError:
        raise

    except (APITimeoutError, APIConnectionError) as exc:
        logger.error("Ollama call failed: %s", type(exc).__name__)
        raise LLMCallFailedError(str(exc)) from exc

    except Exception as exc:
        logger.error("Unexpected Ollama error: %s - %s", type(exc).__name__, exc)
        raise LLMCallFailedError(f"Unexpected Ollama error ({type(exc).__name__}): {exc}") from exc