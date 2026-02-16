"""RAG agent — placeholder for future document retrieval pipeline.

This module defines the interface that a full RAG agent will eventually
implement (Docling + Qwen VL + vector DB).  For now it returns a
friendly placeholder response and logs the query for future analysis.
"""

from typing import Any

from langchain_core.messages import AIMessage

from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.constants import AGENT_RAG
from chat_multi_agents_rag.core.logging import logger

RAG_PLACEHOLDER_RESPONSE = """\
📚 **RAG Agent — Coming Soon**

This agent will provide document-based retrieval and analysis using:

- **Docling** for document parsing and structure extraction
- **Qwen VL** for visual encoding of charts, tables, and diagrams
- **Vector database** (ChromaDB / Pinecone / Weaviate) for hybrid \
search
- **Dense + sparse retrieval** for comprehensive document search

For now, please use the **Coder** or **Web Search** agents for your \
query.

---
*Your query has been logged for future RAG pipeline development.*
"""


def create_rag_node() -> Any:
    """Build the RAG placeholder graph node.

    Returns:
        A callable ``(state) -> partial_state`` for LangGraph.
    """

    def rag_node(state: GlobalState) -> dict[str, Any]:
        """Return a placeholder response and log the query."""
        logger.info("[rag] Invoked (placeholder)")

        # Log the query for future analysis
        global_msgs = state.get("messages", [])
        if global_msgs:
            query = getattr(global_msgs[-1], "content", "")
            logger.info(
                "[rag] Query logged for future pipeline: {}",
                query[:200],
            )

        response = AIMessage(content=RAG_PLACEHOLDER_RESPONSE)

        # Update agent context
        agent_contexts = dict(
            state.get("agent_contexts", {}),
        )
        agent_contexts.setdefault(AGENT_RAG, [])
        agent_contexts[AGENT_RAG].append(response)

        agents_used = list(state.get("agents_used", []))
        agents_used.append(AGENT_RAG)

        return {
            "messages": [response],
            "agent_contexts": agent_contexts,
            "agents_used": agents_used,
        }

    return rag_node
