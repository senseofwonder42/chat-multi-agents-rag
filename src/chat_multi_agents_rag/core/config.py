"""Application settings loaded from environment variables.

All configuration is centralized here via pydantic-settings. Values are
read from the ``.env`` file at project root (or real env vars in
production).  The module exposes a cached ``settings`` singleton so that
every import gets the same instance without re-reading the filesystem.

Usage::

    from chat_multi_agents_rag.core.config import settings
    llm = get_llm(model=settings.default_model)
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Load environment variables as settings.

    Attributes:
        environment: Deployment stage (local / test / dev / preprod / prod).
        log_level: Controls verbosity for Loguru sinks.
        llm_provider: Which LLM backend to use (openrouter / openai / azure).
        openrouter_api_key: API key for OpenRouter.
        openai_api_key: API key for direct OpenAI access.
        azure_openai_api_key: API key for Azure OpenAI.
        azure_openai_endpoint: Azure OpenAI endpoint URL.
        azure_openai_api_version: Azure OpenAI API version.
        default_model: Default model identifier.
        default_temperature: Sampling temperature.
        default_max_tokens: Maximum tokens per response.
        langfuse_enabled: Master toggle for Langfuse tracing.
        langfuse_host: URL of the on-premise Langfuse instance.
        langfuse_public_key: Public key for Langfuse authentication.
        langfuse_secret_key: Secret key for Langfuse authentication.
        tavily_api_key: API key for Tavily web search.
    """

    # ── General ──────────────────────────────────────────────────────
    environment: Literal["local", "test", "dev", "preprod", "prod"] = (
        "local"  # ENVIRONMENT
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = (
        "INFO"  # LOG_LEVEL
    )

    # ── LLM Provider ────────────────────────────────────────────────
    # Switchable provider: "openrouter" | "openai" | "azure"
    llm_provider: Literal["openrouter", "openai", "azure"] = (
        "openrouter"  # LLM_PROVIDER
    )

    # OpenRouter (default)
    openrouter_api_key: str = ""  # OPENROUTER_API_KEY

    # OpenAI (direct)
    openai_api_key: str = ""  # OPENAI_API_KEY

    # Azure OpenAI
    azure_openai_api_key: str = ""  # AZURE_OPENAI_API_KEY
    azure_openai_endpoint: str = ""  # AZURE_OPENAI_ENDPOINT
    azure_openai_api_version: str = (
        "2024-12-01-preview"  # AZURE_OPENAI_API_VERSION
    )

    # Model defaults
    default_model: str = "google/gemini-2.0-flash-001"  # DEFAULT_MODEL
    default_temperature: float = 0.7  # DEFAULT_TEMPERATURE
    default_max_tokens: int = 4096  # DEFAULT_MAX_TOKENS

    # ── Langfuse Observability ──────────────────────────────────────
    langfuse_enabled: bool = False  # LANGFUSE_ENABLED
    langfuse_host: str = ""  # LANGFUSE_HOST
    langfuse_public_key: str = ""  # LANGFUSE_PUBLIC_KEY
    langfuse_secret_key: str = ""  # LANGFUSE_SECRET_KEY

    # ── Storage ─────────────────────────────────────────────────────
    data_dir: str = ".data"  # DATA_DIR — folder for conversations.db

    # ── Tavily Web Search ───────────────────────────────────────────
    tavily_api_key: str = ""  # TAVILY_API_KEY

    # ── Pydantic ────────────────────────────────────────────────────
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` singleton.

    Returns:
        The application-wide settings object.
    """
    return Settings()


settings = get_settings()
