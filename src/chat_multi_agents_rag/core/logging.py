"""Loguru-based logging configuration.

Replaces stdlib ``logging`` with Loguru for structured, coloured output
in the terminal and optional JSON sinks for production environments.

Usage::

    from chat_multi_agents_rag.core.logging import setup_logging, logger

    setup_logging(log_level="DEBUG")
    logger.info("Application started", agent="supervisor")
"""

import sys

from loguru import logger as _loguru_logger

from chat_multi_agents_rag.core.types import LogLevel

# Re-export the global logger so every module does:
#   from chat_multi_agents_rag.core.logging import logger
logger = _loguru_logger


def setup_logging(
    log_level: LogLevel = "INFO",
    *,
    json_logs: bool = False,
) -> None:
    """Configure Loguru sinks.

    Call this **once** at application startup.

    Args:
        log_level: Minimum severity to emit.
        json_logs: If True, emit structured JSON to stdout
            (useful for Docker / production).
    """
    # Remove default Loguru handler to avoid duplicates on re-init.
    logger.remove()

    # ── Stdout sink (always active) ──────────────────────────────
    if json_logs:
        logger.add(
            sys.stdout,
            level=log_level,
            serialize=True,  # JSON output
        )
    else:
        logger.add(
            sys.stdout,
            level=log_level,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:"
                "<cyan>{line}</cyan> — "
                "<level>{message}</level>"
            ),
            colorize=True,
        )

    logger.info(
        "Logging initialised (level={level}, json={json})",
        level=log_level,
        json=json_logs,
    )
