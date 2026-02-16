"""Langfuse integration for tracing and observability.

Provides a factory for the Langfuse ``CallbackHandler`` that is
injected into LangChain/LangGraph calls.  Tracing is entirely
optional — if ``LANGFUSE_ENABLED`` is ``False`` or credentials are
missing, the handler silently returns ``None``.

Usage::

    from chat_multi_agents_rag.observability.langfuse_handler import (
        get_langfuse_handler,
    )

    handler = get_langfuse_handler(
        session_id="abc",
        user_id="user-1",
        tags=["agent:coder"],
    )
    if handler:
        llm.invoke(messages, config={"callbacks": [handler]})
"""

from typing import Any

from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.logging import logger


def get_langfuse_handler(
    *,
    session_id: str = "",
    user_id: str = "",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any | None:
    """Create a Langfuse callback handler if tracing is enabled.

    Args:
        session_id: Chainlit session identifier.
        user_id: Current user identifier.
        tags: List of tags to attach to the trace
            (e.g. ``["agent:coder", "model:gpt-4o"]``).
        metadata: Arbitrary metadata dict for the trace.

    Returns:
        A ``CallbackHandler`` instance, or ``None`` if tracing is
        disabled or Langfuse is unreachable.
    """
    if not settings.langfuse_enabled:
        return None

    if not all(
        [
            settings.langfuse_host,
            settings.langfuse_public_key,
            settings.langfuse_secret_key,
        ]
    ):
        logger.warning(
            "Langfuse enabled but credentials incomplete — tracing disabled",
        )
        return None

    try:
        from langfuse.callback import CallbackHandler

        handler = CallbackHandler(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            session_id=session_id or None,
            user_id=user_id or None,
            tags=tags or [],
            metadata=metadata or {},
        )
        logger.debug(
            "Langfuse handler created (session={})",
            session_id,
        )
        return handler

    except ImportError:
        logger.warning(
            "langfuse package not installed — tracing disabled",
        )
        return None
    except Exception as exc:
        logger.error(
            "Failed to create Langfuse handler: {}",
            exc,
        )
        return None
