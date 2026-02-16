"""Web Search agent — performs real-time web searches.

Uses the Tavily search API via LangChain's ``TavilySearchResults`` tool
to find current information, then synthesises the results into a cited,
human-readable answer.
"""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.constants import (
    AGENT_WEB_SEARCH,
    MAX_AGENT_RETRIES,
)
from chat_multi_agents_rag.core.logging import logger
from chat_multi_agents_rag.llm.provider import get_llm

WEB_SEARCH_SYSTEM_PROMPT = """\
You are a web research assistant.  You have access to a web search tool
that returns recent, factual results from the internet.

Guidelines:
- Use the search tool to find up-to-date information
- Synthesise information from multiple results into a coherent answer
- Always cite your sources with URLs
- If results are ambiguous, present multiple viewpoints
- Clearly distinguish facts from your own analysis
- If the search returns no useful results, say so honestly

Format citations as markdown links: [Source Title](url)
"""


def _get_search_tool() -> Any:
    """Lazily create the Tavily search tool.

    Returns:
        A ``TavilySearchResults`` tool instance, or ``None`` if
        the API key is not configured.
    """
    if not settings.tavily_api_key:
        logger.warning(
            "TAVILY_API_KEY not set — web search will be a placeholder",
        )
        return None

    try:
        from langchain_community.tools.tavily_search import (
            TavilySearchResults,
        )

        return TavilySearchResults(
            max_results=5,
            tavily_api_key=settings.tavily_api_key,
        )
    except ImportError:
        logger.warning(
            "tavily-python not installed — web search unavailable",
        )
        return None


def create_web_search_node(
    **llm_kwargs: Any,
) -> Any:
    """Build the web search agent graph node.

    If a Tavily API key is present, uses
    ``langgraph.prebuilt.create_react_agent`` to give the LLM
    tool-calling capabilities.  Otherwise, falls back to a
    simple LLM call and notes the limitation.

    Args:
        **llm_kwargs: Overrides forwarded to :func:`get_llm`.

    Returns:
        A callable ``(state) -> partial_state`` for LangGraph.
    """
    llm = get_llm(**llm_kwargs)
    search_tool = _get_search_tool()

    # If we have the tool, build a tool-calling ReAct agent
    react_agent: Any = None
    if search_tool is not None:
        try:
            from langgraph.prebuilt import create_react_agent

            react_agent = create_react_agent(
                llm,
                tools=[search_tool],
                prompt=WEB_SEARCH_SYSTEM_PROMPT,
            )
        except Exception:
            logger.warning(
                "Could not create ReAct agent for web search; "
                "falling back to direct LLM",
            )

    def web_search_node(
        state: GlobalState,
    ) -> dict[str, Any]:
        """Process a search query and return cited results."""
        logger.info("[web_search] Invoked")

        # Get the latest query
        global_msgs = state.get("messages", [])
        query_content = ""
        if global_msgs:
            query_content = getattr(
                global_msgs[-1],
                "content",
                "",
            )

        response: AIMessage | None = None

        for attempt in range(MAX_AGENT_RETRIES):
            try:
                if react_agent is not None:
                    # Use tool-calling agent
                    result = react_agent.invoke(
                        {
                            "messages": [
                                HumanMessage(
                                    content=query_content,
                                ),
                            ],
                        },
                    )
                    # Extract last AI message
                    for msg in reversed(
                        result.get("messages", []),
                    ):
                        if isinstance(msg, AIMessage):
                            response = msg
                            break
                    if response is None:
                        response = AIMessage(
                            content="No results found.",
                        )
                else:
                    # Fallback: direct LLM without tools
                    response = llm.invoke(
                        [
                            SystemMessage(
                                content=(
                                    WEB_SEARCH_SYSTEM_PROMPT
                                    + "\n\nNote: Web search tool is "
                                    "not configured. Answer based on "
                                    "your training data and clearly "
                                    "state that results may not be "
                                    "current."
                                ),
                            ),
                            HumanMessage(
                                content=query_content,
                            ),
                        ],
                    )
                break

            except Exception as exc:
                logger.warning(
                    "[web_search] Attempt {}/{} failed: {}",
                    attempt + 1,
                    MAX_AGENT_RETRIES,
                    exc,
                )
                if attempt == MAX_AGENT_RETRIES - 1:
                    response = AIMessage(
                        content=(
                            "⚠️ Web search encountered an error. "
                            "Please try again."
                        ),
                    )

        assert response is not None

        # Update agent context
        agent_contexts = dict(
            state.get("agent_contexts", {}),
        )
        agent_contexts.setdefault(AGENT_WEB_SEARCH, [])
        agent_contexts[AGENT_WEB_SEARCH].append(response)

        agents_used = list(state.get("agents_used", []))
        agents_used.append(AGENT_WEB_SEARCH)

        logger.info(
            "[web_search] Response generated ({} chars)",
            len(response.content),
        )

        return {
            "messages": [response],
            "agent_contexts": agent_contexts,
            "agents_used": agents_used,
        }

    return web_search_node
