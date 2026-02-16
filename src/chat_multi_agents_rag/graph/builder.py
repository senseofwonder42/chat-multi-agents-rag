"""LangGraph StateGraph builder for the multi-agent workflow.

Constructs the graph dynamically based on which agents the user has
enabled.  The flow is::

    START → supervisor → {coder | web_search | rag} → supervisor → …
          ↘ FINISH → END

The supervisor decides on each iteration whether to route to an agent
or to finish.
"""

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from chat_multi_agents_rag.agents.coder import create_coder_node
from chat_multi_agents_rag.agents.rag import create_rag_node
from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.agents.supervisor import (
    create_supervisor_node,
)
from chat_multi_agents_rag.agents.web_search import (
    create_web_search_node,
)
from chat_multi_agents_rag.core.constants import (
    AGENT_CODER,
    AGENT_RAG,
    AGENT_WEB_SEARCH,
    FINISH,
)
from chat_multi_agents_rag.core.logging import logger


def _route_from_supervisor(
    state: GlobalState,
) -> str:
    """Conditional edge: read ``next_agent`` and return edge key.

    Args:
        state: Current graph state.

    Returns:
        The name of the next node, or ``END`` when finished.
    """
    next_agent = state.get("next_agent", FINISH)
    if next_agent == FINISH:
        return END
    return next_agent


def build_graph(
    llm: Any,
    active_agents: dict[str, bool] | None = None,
    interrupt_before_agents: list[str] | None = None,
) -> Any:
    """Construct and compile the multi-agent StateGraph.

    Args:
        llm: The LLM instance used by the supervisor and agents.
        active_agents: Mapping of agent name → enabled flag.
            Defaults to all agents enabled.
        interrupt_before_agents: List of agent names that require
            human approval before executing.  The graph will pause
            before these nodes so the UI can ask the user.

    Returns:
        A compiled LangGraph ``Runnable`` ready for ``.invoke()``
        or ``.astream()``.
    """
    if active_agents is None:
        active_agents = {
            AGENT_CODER: True,
            AGENT_WEB_SEARCH: True,
            AGENT_RAG: True,
        }

    logger.info(
        "Building graph with agents: {}",
        {k: v for k, v in active_agents.items() if v},
    )

    graph = StateGraph(GlobalState)

    # ── Add supervisor node ──────────────────────────────────────
    supervisor_node = create_supervisor_node(llm)
    graph.add_node("supervisor", supervisor_node)

    # ── Add agent nodes (only enabled ones) ──────────────────────
    conditional_map: dict[str, str] = {}

    if active_agents.get(AGENT_CODER, False):
        graph.add_node(AGENT_CODER, create_coder_node())
        graph.add_edge(AGENT_CODER, "supervisor")
        conditional_map[AGENT_CODER] = AGENT_CODER

    if active_agents.get(AGENT_WEB_SEARCH, False):
        graph.add_node(
            AGENT_WEB_SEARCH,
            create_web_search_node(),
        )
        graph.add_edge(AGENT_WEB_SEARCH, "supervisor")
        conditional_map[AGENT_WEB_SEARCH] = AGENT_WEB_SEARCH

    if active_agents.get(AGENT_RAG, False):
        graph.add_node(AGENT_RAG, create_rag_node())
        graph.add_edge(AGENT_RAG, "supervisor")
        conditional_map[AGENT_RAG] = AGENT_RAG

    # END is always a valid route
    conditional_map[END] = END

    # ── Wire edges ───────────────────────────────────────────────
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        conditional_map,
    )

    # Determine which nodes to interrupt before
    interrupt_nodes = []
    if interrupt_before_agents:
        for agent_name in interrupt_before_agents:
            if agent_name in conditional_map:
                interrupt_nodes.append(agent_name)

    checkpointer = MemorySaver()
    compiled = graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_nodes or None,
    )
    logger.info(
        "Graph compiled (interrupt_before={})",
        interrupt_nodes or "none",
    )
    return compiled
