"""
app/llm/llm_router.py
----------------------
Central LLM provider router.

This is the ONLY file that llm_service.py imports call_llm() and
safe_parse_json() from. It reads LLM_PROVIDER from settings and
dispatches every call to the correct client — no other file needs
to know which provider is active.

To switch provider: change LLM_PROVIDER in your .env file.
No code changes required anywhere else.

Supported providers:
    "openai"  ->  app/llm/openai_client.py   (default)
    "ollama"  ->  app/llm/ollama_client.py   (local: Llama, Mistral, Phi...)
    "gemini"  ->  app/llm/gemini_client.py   (Google Gemini)

Adding a new provider:
    1. Create app/llm/<name>_client.py with a call_llm_<name>() function
       matching the exact same signature as call_llm_openai().
    2. Add one entry to _PROVIDER_MAP below.
    3. Set LLM_PROVIDER=<name> in .env.
    That is all — zero changes needed in llm_service.py, pipeline.py, or anywhere else.
"""

from typing import Any

from app.core.config import get_settings
from app.core.exceptions import LLMCallFailedError
from app.core.logging import get_logger

# Re-export schema constants so llm_service.py import stays the same
from app.llm.openai_client import (
    SECURITY_SCHEMA,
    EXTRACTION_SCHEMA,
    safe_parse_json,           # backward-compatible shim — works for all providers
)

logger = get_logger(__name__)


# -- Provider map -------------------------------------------------------------
# Maps the LLM_PROVIDER string to the actual async call function.
# Import lazily inside the function to avoid loading unused dependencies.

def _get_provider_fn(provider: str):
    """
    Return the call function for the given provider name.
    Raises LLMCallFailedError with a clear message for unknown providers.
    """
    if provider == "openai":
        from app.llm.openai_client import call_llm_openai
        return call_llm_openai

    if provider == "ollama":
        from app.llm.ollama_client import call_llm_ollama
        return call_llm_ollama

    if provider == "gemini":
        from app.llm.gemini_client import call_llm_gemini
        return call_llm_gemini

    raise LLMCallFailedError(
        f"Unknown LLM provider: '{provider}'. "
        f"Supported values: 'openai', 'ollama', 'gemini'. "
        f"Check the LLM_PROVIDER setting in your .env file."
    )


# -- Public call_llm ----------------------------------------------------------

async def call_llm(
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
    Route an LLM call to the provider configured in settings.

    This function has the EXACT same signature as call_llm_openai(),
    call_llm_ollama(), and call_llm_gemini(). llm_service.py calls this
    and never needs to know which provider is active.

    Args:
        system_prompt:   Trusted system instructions.
        user_content:    Document text (untrusted, wrapped in delimiters).
        temperature:     Sampling temperature (0.0 = deterministic).
        max_tokens:      Max output tokens.
        call_label:      Label for TIMER and debug logs.
        field_overrides: Explicit field=value pairs injected into user message.
        output_schema:   JSON Schema dict for structured output enforcement.

    Returns:
        Parsed dict from the model response.

    Raises:
        LLMCallFailedError on failure or unknown provider.
    """
    settings = get_settings()
    provider = settings.llm_provider.lower().strip()

    logger.debug("LLM router: provider='%s' | label='%s'", provider, call_label or "-")

    call_fn = _get_provider_fn(provider)

    return await call_fn(
        system_prompt=system_prompt,
        user_content=user_content,
        temperature=temperature,
        max_tokens=max_tokens,
        call_label=call_label,
        field_overrides=field_overrides,
        output_schema=output_schema,
    )