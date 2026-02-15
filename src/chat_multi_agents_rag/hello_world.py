import logging

from chat_multi_agents_rag.core.config import settings

logger = logging.getLogger(__name__)


class HelloWorld:
    @staticmethod
    def print_hello_world() -> None:
        logger.info("Hello world function started")
        print(
            "Hello world (project : Chat Multi Agents Rag,"
            f" env : {settings.environment})"
        )
        logger.info("Hello world function ended")
