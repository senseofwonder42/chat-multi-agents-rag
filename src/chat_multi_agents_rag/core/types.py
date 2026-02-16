"""Domain-specific type aliases used throughout the application.

Centralising types here avoids scattered ``Literal`` definitions and
makes refactoring easier—change once, apply everywhere.
"""

from typing import Literal

# ── Agent types ──────────────────────────────────────────────────────
AgentName = Literal["coder", "web_search", "rag"]
"""Valid agent identifiers used in routing and state tracking."""

# ── LLM provider types ──────────────────────────────────────────────
LLMProvider = Literal["openrouter", "openai", "azure"]
"""Supported LLM backend providers."""

# ── Routing ──────────────────────────────────────────────────────────
RoutingDecision = Literal["coder", "web_search", "rag", "FINISH"]
"""Possible outputs of the supervisor's routing logic."""

# ── Log levels ───────────────────────────────────────────────────────
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
"""Loguru-compatible log level names."""
