import logging

from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.logging import setup_logging
from chat_multi_agents_rag.hello_world import HelloWorld

logger = logging.getLogger(__name__)


def main() -> None:
    # Setup logging
    setup_logging(log_level=settings.log_level)

    # Start the application
    logger.info("Application started")
    HelloWorld.print_hello_world()


if __name__ == "__main__":
    main()
