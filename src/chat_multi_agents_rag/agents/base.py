"""Base agent utilities: context middleware, node factory, message helpers.

Refactored from ``notebooks/utils_agents.py`` into production-grade code
with Loguru logging, structured error handling, and Langfuse-ready hooks.
"""

from typing import Any, Callable

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.constants import MAX_AGENT_RETRIES
from chat_multi_agents_rag.core.logging import logger

# ── Message helpers ──────────────────────────────────────────────────


def clean_message_for_llm(
    msg: BaseMessage,
) -> BaseMessage | None:
    """Strip metadata that may confuse downstream LLM calls.

    Args:
        msg: Any LangChain message object.

    Returns:
        A cleaned copy, or ``None`` if the message should be dropped
        (e.g. empty content, orphaned ``ToolMessage``).
    """
    if isinstance(msg, ToolMessage):
        return None

    content = getattr(msg, "content", "")
    if content == "":
        return None

    if isinstance(msg, SystemMessage):
        return SystemMessage(content=content)
    if isinstance(msg, HumanMessage):
        return HumanMessage(content=content)
    if isinstance(msg, AIMessage):
        return AIMessage(
            content=content,
            additional_kwargs={},
            response_metadata={},
        )
    return msg


# ── Context middleware ───────────────────────────────────────────────


class AgentContextMiddleware:
    """Isolates per-agent conversation context.

    Each agent sees only its own history plus the latest supervisor
    instruction, preventing cross-contamination between specialist
    agents.

    Args:
        agent_name: Unique identifier of the agent.
        system_prompt: System message injected at the start of
            the agent's context window.
    """

    def __init__(self, agent_name: str, system_prompt: str) -> None:
        self.agent_name = agent_name
        self.system_prompt = system_prompt

    def prepare_input(
        self,
        state: GlobalState,
    ) -> dict[str, list[BaseMessage]]:
        """Build an isolated message list for the agent.

        Args:
            state: Current global graph state.

        Returns:
            ``{"messages": [...]}`` ready to pass into the agent
            executor.
        """
        logger.debug(
            "[{}] Preparing isolated context",
            self.agent_name,
        )

        agent_history: list[Any] = state.get(
            "agent_contexts",
            {},
        ).get(self.agent_name, [])

        # Find the most recent supervisor instruction
        current_instruction: BaseMessage | None = None
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, SystemMessage) and (
                "[Instruction" in msg.content
            ):
                current_instruction = msg
                break

        # Build isolated context
        isolated: list[BaseMessage] = [
            SystemMessage(content=self.system_prompt),
        ]

        # Append recent agent history (last 6 messages)
        if agent_history:
            isolated.extend(agent_history[-6:])

        if current_instruction:
            isolated.append(current_instruction)

        logger.debug(
            "[{}] Context size: {} messages",
            self.agent_name,
            len(isolated),
        )
        return {"messages": isolated}

    def process_output(
        self,
        state: GlobalState,
        agent_output: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge agent output back into global state.

        Updates the agent's own context history and places the last
        message onto the global ``messages`` list.

        Args:
            state: Current global graph state.
            agent_output: Raw output from the agent executor.

        Returns:
            Partial state update to be merged by LangGraph.
        """
        if not agent_output.get("messages"):
            logger.warning(
                "[{}] No messages in agent output",
                self.agent_name,
            )
            return {}

        agent_contexts = dict(
            state.get("agent_contexts", {}),
        )
        if self.agent_name not in agent_contexts:
            agent_contexts[self.agent_name] = []

        agent_contexts[self.agent_name].extend(
            agent_output["messages"],
        )

        last_message = agent_output["messages"][-1]
        logger.info(
            "[{}] Produced response ({} chars)",
            self.agent_name,
            len(getattr(last_message, "content", "")),
        )

        return {
            "messages": [last_message],
            "agent_contexts": agent_contexts,
        }


# ── Node factory ─────────────────────────────────────────────────────


def create_agent_node(
    agent_name: str,
    system_prompt: str,
    agent_executor: Any,
) -> Callable[[GlobalState], dict[str, Any]]:
    """Create a LangGraph node function for an agent.

    Wraps the agent executor with context isolation middleware
    and automatic retry on transient JSON / parsing errors.

    Args:
        agent_name: Unique identifier of the agent.
        system_prompt: System message for this agent.
        agent_executor: A compiled LangGraph ``Runnable`` (e.g.
            ``create_react_agent`` output).

    Returns:
        A callable ``(state) -> partial_state`` ready for use as a
        LangGraph node.
    """
    middleware = AgentContextMiddleware(agent_name, system_prompt)

    def node(state: GlobalState) -> dict[str, Any]:
        """Execute the agent with retry and context isolation."""
        last_error: str | None = None

        for attempt in range(MAX_AGENT_RETRIES):
            try:
                isolated_input = middleware.prepare_input(state)
                agent_output = agent_executor.invoke(
                    isolated_input,
                )
                result = middleware.process_output(
                    state,
                    agent_output,
                )
                # Track which agents have been used
                agents_used = list(
                    state.get("agents_used", []),
                )
                agents_used.append(agent_name)
                result["agents_used"] = agents_used
                return result

            except Exception as exc:
                last_error = str(exc)
                err_lower = last_error.lower()
                retriable_keywords = (
                    "json",
                    "parse",
                    "invalid",
                    "malformed",
                    "badrequesterror",
                )
                if any(kw in err_lower for kw in retriable_keywords):
                    logger.warning(
                        "[{}] Retriable error (attempt {}/{}): {}",
                        agent_name,
                        attempt + 1,
                        MAX_AGENT_RETRIES,
                        last_error,
                    )
                    continue
                # Non-retriable → break immediately
                logger.error(
                    "[{}] Non-retriable error: {}",
                    agent_name,
                    last_error,
                )
                break

        # All attempts failed
        logger.error(
            "[{}] Failed after {} attempts: {}",
            agent_name,
            MAX_AGENT_RETRIES,
            last_error,
        )
        error_msg = AIMessage(
            content=(
                f"⚠️ Agent **{agent_name}** encountered an error "
                f"after {MAX_AGENT_RETRIES} attempts and could not "
                "produce a response."
            ),
        )
        return {"messages": [error_msg]}

    return node
