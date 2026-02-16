"""LLM provider factory — switchable between OpenRouter, OpenAI, Azure.

The provider is selected by the ``LLM_PROVIDER`` environment variable
(default: ``openrouter``).  Every module that needs an LLM calls
:func:`get_llm` instead of constructing one directly, which keeps the
rest of the codebase provider-agnostic.

Usage::

    from chat_multi_agents_rag.llm.provider import get_llm

    llm = get_llm()                          # defaults from settings
    llm = get_llm(model="gpt-4o", temperature=0.2)  # override
"""

from langchain_openai import ChatOpenAI

from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.logging import logger


def get_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """Return a configured ``ChatOpenAI``-compatible LLM instance.

    The same ``ChatOpenAI`` class works for all three providers because
    OpenRouter and Azure both expose an OpenAI-compatible endpoint.

    Args:
        model: Model identifier.  Defaults to ``settings.default_model``.
        temperature: Sampling temperature.  Defaults to
            ``settings.default_temperature``.
        max_tokens: Max output tokens.  Defaults to
            ``settings.default_max_tokens``.
        streaming: Whether to enable streaming.

    Returns:
        A ready-to-use LangChain chat model.

    Raises:
        ValueError: If the configured provider is not supported or if
            required API keys are missing.
    """
    _model = model or settings.default_model
    _temperature = (
        temperature
        if temperature is not None
        else settings.default_temperature
    )
    _max_tokens = max_tokens or settings.default_max_tokens
    provider = settings.llm_provider

    logger.debug(
        "Building LLM (provider={}, model={}, temp={}, max_tok={})",
        provider,
        _model,
        _temperature,
        _max_tokens,
    )

    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is required when LLM_PROVIDER='openrouter'"
            )
        return ChatOpenAI(
            model=_model,
            temperature=_temperature,
            max_tokens=_max_tokens,
            streaming=streaming,
            openai_api_key=settings.openrouter_api_key,
            openai_api_base="https://openrouter.ai/api/v1",
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER='openai'"
            )
        return ChatOpenAI(
            model=_model,
            temperature=_temperature,
            max_tokens=_max_tokens,
            streaming=streaming,
            openai_api_key=settings.openai_api_key,
        )

    if provider == "azure":
        if not settings.azure_openai_api_key:
            raise ValueError(
                "AZURE_OPENAI_API_KEY is required when LLM_PROVIDER='azure'"
            )
        return ChatOpenAI(
            model=_model,
            temperature=_temperature,
            max_tokens=_max_tokens,
            streaming=streaming,
            openai_api_key=settings.azure_openai_api_key,
            openai_api_base=settings.azure_openai_endpoint,
            default_headers={
                "api-key": settings.azure_openai_api_key,
            },
        )

    raise ValueError(f"Unsupported LLM provider: {provider!r}")
