"""Project-wide constants.

All magic numbers, label strings, and structural limits live here so
they can be changed in one place.
"""

from pathlib import Path
from typing import Final

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT: Final[Path] = Path(__file__).parent.parent.parent.parent

# ── Agent identifiers ────────────────────────────────────────────────
AGENT_CODER: Final[str] = "coder"
AGENT_CODE_EXECUTOR: Final[str] = "code_executor"
AGENT_WEB_SEARCH: Final[str] = "web_search"
AGENT_RAG: Final[str] = "rag"
AGENT_SUPERVISOR: Final[str] = "supervisor"

ALL_AGENTS: Final[list[str]] = [
    AGENT_CODER,
    AGENT_WEB_SEARCH,
    AGENT_RAG,
]

# ── Workflow limits ──────────────────────────────────────────────────
MAX_SUPERVISOR_LOOPS: Final[int] = 6
"""Maximum number of supervisor→agent round-trips before forcing END."""

MAX_AGENT_RETRIES: Final[int] = 3
"""Per-agent retry count for transient errors (JSON parse, etc.)."""

CODE_EXEC_TIMEOUT: Final[int] = 30
"""Timeout in seconds for sandboxed code execution."""

# ── Routing ──────────────────────────────────────────────────────────
FINISH: Final[str] = "FINISH"
"""Sentinel value the supervisor returns when the task is complete."""

# ── UI ───────────────────────────────────────────────────────────────
AGENT_ICONS: Final[dict[str, str]] = {
    AGENT_CODER: "💻",
    AGENT_CODE_EXECUTOR: "⚡",
    AGENT_WEB_SEARCH: "🔍",
    AGENT_RAG: "📚",
    AGENT_SUPERVISOR: "🧠",
}
