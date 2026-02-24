"""LangGraph-compatible conversation state definition.

``GlobalState`` is a :class:`~typing.TypedDict` consumed by every node
in the graph.  Using ``TypedDict`` (rather than Pydantic) is the
idiomatic LangGraph pattern and avoids serialisation overhead.

The ``messages`` field uses the ``Annotated[..., add_messages]`` pattern
so that new messages are *appended* rather than overwriting the list.
"""

from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict


class GlobalState(TypedDict, total=False):
    """Shared state flowing through the multi-agent graph.

    Attributes:
        messages: Conversation history with automatic merge via
            ``add_messages``.
        next_agent: Name of the agent selected by the supervisor for
            the current turn (empty string when undecided).
        loop_count: Number of supervisor iterations executed so far.
            Used to enforce ``MAX_SUPERVISOR_LOOPS``.
        initial_query: The original user question, preserved for
            reference across the workflow.
        agents_used: Ordered list of agent names invoked so far in the
            current workflow.
        agent_contexts: Per-agent message history keyed by agent name.
            Enables context isolation between agents.
        final_answer: Consolidated answer to return to the user.
            Empty until the supervisor decides the task is done.
        active_agents: Mapping of agent name → enabled flag, driven by
            the Chainlit toggle buttons.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    next_agent: str
    loop_count: int
    initial_query: str
    agents_used: list[str]
    agent_contexts: dict[str, list[Any]]
    final_answer: str
    active_agents: dict[str, bool]
    pending_code: list[dict[str, str]]
