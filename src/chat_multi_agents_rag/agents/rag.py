"""RAG agent — document retrieval pipeline.

This module provides document-based retrieval and analysis using:
- HuggingFace Jina embeddings
- PGVector for hybrid search
"""

import os
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.constants import AGENT_RAG
from chat_multi_agents_rag.core.logging import logger


def create_rag_node(llm: Any = None) -> Any:
    """Build the RAG graph node.

    Args:
        llm: The LLM model to generate the response based on the context.

    Returns:
        A callable ``(state) -> partial_state`` for LangGraph.
    """
    
    pg_conn = os.getenv("PG_CONNECTION_STRING", "postgresql://user:password@localhost:5432/rag_db")
    
    try:
        from langchain_postgres.vectorstores import PGVector
        from chat_multi_agents_rag.core.embeddings import get_jina_embeddings
        
        embeddings = get_jina_embeddings()
        
        vectorstore = PGVector(
            embeddings=embeddings,
            collection_name="knowledge_base",
            connection=pg_conn,
            use_jsonb=True,
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        rag_ready = True
    except Exception as e:
        logger.warning(f"RAG dependencies or DB connection failed: {e}")
        rag_ready = False

    def rag_node(state: GlobalState, config: RunnableConfig) -> dict[str, Any]:
        """Perform document retrieval and log the query."""
        logger.info("[rag] Invoked")

        global_msgs = state.get("messages", [])
        query = ""
        if global_msgs:
            query = getattr(global_msgs[-1], "content", "")

        if not rag_ready or llm is None:
            response = AIMessage(content="⚠️ **RAG System Unavailable**\n\nThe vector database, dependencies or LLM are not properly configured.")
        else:
            logger.info("[rag] Retrieving documents for: {}", query[:100])
            try:
                # Retrieve context
                docs = retriever.invoke(query)
                context_str = "\\n\\n".join([d.page_content for d in docs])
                
                if not context_str.strip():
                     context_str = "No relevant documents found."
                     
                logger.info("[rag] Found {} documents.", len(docs))
                
                from chat_multi_agents_rag.prompts.loader import load_prompt
                system_prompt = load_prompt("rag_system.jinja", context=context_str)
                
                # Generate answer
                prompt_messages = [
                    ("system", system_prompt),
                    ("human", "{query}")
                ]
                prompt = ChatPromptTemplate.from_messages(prompt_messages)
                
                chain = prompt | llm
                result = chain.invoke({"context": context_str, "query": query}, config=config)
                
                if hasattr(result, "content"):
                    response = result
                else:
                    response = AIMessage(content=str(result))
                    
            except Exception as e:
                logger.error("[rag] Error during retrieval/generation: {}", e, exc_info=True)
                response = AIMessage(content=f"❌ **Error during RAG execution:** {e}")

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
