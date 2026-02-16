"""CLI entry point for the multi-agent chat application.

Launches the Chainlit UI server.  This module is referenced by the
``[project.scripts]`` section in ``pyproject.toml`` as ``start-app``.

Usage::

    # Via script entry point
    uv run start-app

    # Or run Chainlit directly (with hot-reload)
    chainlit run src/chat_multi_agents_rag/app.py -w
"""

import subprocess
import sys
from pathlib import Path

from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.logging import logger, setup_logging


def main() -> None:
    """Launch the Chainlit server."""
    setup_logging(log_level=settings.log_level)
    logger.info("Starting Multi-Agent Chat application")

    app_path = Path(__file__).parent / "app.py"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "chainlit",
            "run",
            str(app_path),
            "-w",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
