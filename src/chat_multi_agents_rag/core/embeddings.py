"""Embedding optimization and lazy loading utility.

This module provides a singleton accessor for the HuggingFace embeddings
model to ensure it is only loaded into memory once per application lifecycle,
reducing latency and redundant memory usage on subsequent calls.
"""

from functools import lru_cache
from typing import Any

from chat_multi_agents_rag.core.logging import logger

@lru_cache(maxsize=1)
def get_jina_embeddings() -> Any:
    """Lazy load and return the Jina embedding model.

    Initializes the HuggingFaceEmbeddings instance on the first call
    and returns the cached instance on subsequent calls.

    Returns:
        The instantiated HuggingFaceEmbeddings model for Jina.
    """
    logger.info("Initializing Jina embeddings model (this should only happen once)...")
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        
        embeddings = HuggingFaceEmbeddings(
            model_name="jinaai/jina-embeddings-v5-text-small-retrieval",
            model_kwargs={'trust_remote_code': True, 'device': 'cuda'}
        )
        logger.info("Jina embeddings loaded successfully.")
        return embeddings
    except ImportError:
        logger.error("Failed to import langchain_huggingface. Please run `uv add langchain-huggingface`.")
        raise
    except Exception as e:
        logger.error(f"Error loading Jina embeddings: {e}")
        raise
