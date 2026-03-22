"""
app/core/config.py
───────────────────
Centralised settings via pydantic-settings.

All values can be overridden with environment variables or a .env file.
New additions:
  * secret_key              -- HS256 signing key for JWTs
  * jwt_algorithm           -- always HS256
  * access_token_expire_minutes -- token TTL (default 60 min)
  * log_level               -- controls verbosity for console + file handlers
  * log_file_path           -- directory where daily rotating logs are written
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- App -------------------------------------------------------------------
    app_env: str = "development"       # "development" | "production"
    app_name: str = "Insurance Document Extraction API"
    app_version: str = "2.0.0"

    # -- JWT / Auth ------------------------------------------------------------
    secret_key: str = "CHANGE_ME_IN_PRODUCTION_USE_A_LONG_RANDOM_STRING"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60    # 1 hour

    # -- Database --------------------------------------------------------------
    sqlite_db_url: str = "sqlite+aiosqlite:///./data/users.db"

    # -- OpenAI ----------------------------------------------------------------
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # -- LLM behaviour ---------------------------------------------------------
    llm_max_retries: int = 3
    llm_retry_base_delay: float = 1.0
    llm_timeout_seconds: float = 300.0   # raised: large XLSX chunks need 3-4 min
    llm_extraction_max_tokens: int = 4096

    # -- Pipeline --------------------------------------------------------------
    extraction_max_retries: int = 2
    confidence_threshold: float = 0.5

    # -- File upload -----------------------------------------------------------
    max_file_size_mb: int = 10

    # -- LLM provider ----------------------------------------------------------
    # llm_provider: which LLM backend to use.
    #   "openai"  -> OpenAI API (default, current behaviour)
    #   "ollama"  -> local Ollama server (Llama, Mistral, Phi, etc.)
    #   "gemini"  -> Google Gemini API
    # Override via LLM_PROVIDER env var.
    llm_provider: str = "openai"

    # ollama_base_url: base URL of your local Ollama server.
    #   Default: http://localhost:11434 (Ollama default port)
    #   Override via OLLAMA_BASE_URL env var.
    ollama_base_url: str = "http://localhost:11434"

    # ollama_model: which model Ollama should run.
    #   Examples: "llama3", "mistral", "phi3", "gemma2"
    #   Override via OLLAMA_MODEL env var.
    ollama_model: str = "llama3"

    # gemini_api_key: Google Gemini API key.
    #   Override via GEMINI_API_KEY env var.
    gemini_api_key: str = ""

    # gemini_model: Gemini model name.
    #   Examples: "gemini-1.5-pro", "gemini-1.5-flash"
    #   Override via GEMINI_MODEL env var.
    gemini_model: str = "gemini-1.5-flash"

        # -- Logging ---------------------------------------------------------------
    # log_level: controls verbosity for both console and file handlers.
    #   Accepted values: DEBUG | INFO | WARNING | ERROR | CRITICAL
    #   Override via LOG_LEVEL env var.
    log_level: str = "INFO"

    # log_file_path: directory where rotating log files are written.
    #   One file per day: <log_file_path>/app_YYYY-MM-DD.log
    #   Old files are kept for LOG_RETENTION_DAYS days then deleted automatically.
    #   Override via LOG_FILE_PATH env var (e.g. /var/log/myapp).
    log_file_path: str = "logs"

    # log_retention_days: number of daily log files to keep before deletion.
    #   Default 30 days. Override via LOG_RETENTION_DAYS env var.
    log_retention_days: int = 30

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()