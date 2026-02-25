"""LangGraph StateGraph builder for the multi-agent workflow.

Constructs the graph dynamically based on which agents the user has
enabled.  The flow is::

    START → supervisor → {coder | web_search | rag} → supervisor → …
              ↘ FINISH → END

When the coder agent is active, it routes through a conditional edge:
if Python code blocks were extracted, the graph goes through
``code_executor`` (with an interrupt for user approval) before
returning to the supervisor.
"""

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from chat_multi_agents_rag.agents.code_executor import (
    create_code_executor_node,
)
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
    AGENT_CODE_EXECUTOR,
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


def _route_after_coder(
    state: GlobalState,
) -> str:
    """Conditional edge after coder: go to executor if code pending.

    If the coder produced Python code blocks (stored in
    ``pending_code``), route to the ``code_executor`` for review
    and execution.  Otherwise, go straight back to the supervisor.

    Args:
        state: Current graph state.

    Returns:
        ``"code_executor"`` or ``"supervisor"``.
    """
    pending = state.get("pending_code", [])
    if pending:
        return AGENT_CODE_EXECUTOR
    return "supervisor"


def build_graph(
    llm: Any,
    active_agents: dict[str, bool] | None = None,
    interrupt_before_agents: list[str] | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Construct and compile the multi-agent StateGraph.

    Args:
        llm: The LLM instance used by the supervisor and agents.
        active_agents: Mapping of agent name → enabled flag.
            Defaults to all agents enabled.
        interrupt_before_agents: List of agent names that require
            human approval before executing.  The graph will pause
            before these nodes so the UI can ask the user.
        checkpointer: Optional pre-existing checkpointer.  If
            ``None``, a new ``MemorySaver`` is created.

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

        # Add code_executor node wired after coder
        graph.add_node(
            AGENT_CODE_EXECUTOR, create_code_executor_node(),
        )
        # coder → conditional → (code_executor | supervisor)
        graph.add_conditional_edges(
            AGENT_CODER,
            _route_after_coder,
            {
                AGENT_CODE_EXECUTOR: AGENT_CODE_EXECUTOR,
                "supervisor": "supervisor",
            },
        )
        # code_executor → supervisor
        graph.add_edge(AGENT_CODE_EXECUTOR, "supervisor")

        conditional_map[AGENT_CODER] = AGENT_CODER

    if active_agents.get(AGENT_WEB_SEARCH, False):
        graph.add_node(
            AGENT_WEB_SEARCH,
            create_web_search_node(),
        )
        graph.add_edge(AGENT_WEB_SEARCH, "supervisor")
        conditional_map[AGENT_WEB_SEARCH] = AGENT_WEB_SEARCH

    if active_agents.get(AGENT_RAG, False):
        graph.add_node(AGENT_RAG, create_rag_node(llm))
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
    # Default: interrupt before code_executor (not coder)
    interrupt_nodes = []
    if interrupt_before_agents:
        for agent_name in interrupt_before_agents:
            is_executor = (
                agent_name == AGENT_CODE_EXECUTOR
                and AGENT_CODER in conditional_map
            )
            if is_executor:
                interrupt_nodes.append(AGENT_CODE_EXECUTOR)
            elif agent_name in conditional_map:
                interrupt_nodes.append(agent_name)

    if checkpointer is None:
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
