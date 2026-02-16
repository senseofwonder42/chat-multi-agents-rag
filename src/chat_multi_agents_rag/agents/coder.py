"""Coder agent — handles programming-related queries.

The coder agent generates, explains, and debugs code across multiple
programming languages.  It uses the LLM directly (no external tools)
with a specialised system prompt.
"""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.constants import (
    AGENT_CODER,
    MAX_AGENT_RETRIES,
)
from chat_multi_agents_rag.core.logging import logger
from chat_multi_agents_rag.llm.provider import get_llm

CODER_SYSTEM_PROMPT = """\
You are an expert software engineer and coding assistant.

Your capabilities:
- Generate clean, well-documented code in any programming language
- Debug and fix code issues with clear explanations
- Provide code reviews and optimisation suggestions
- Explain complex algorithms and design patterns
- Write unit tests and documentation

Guidelines:
- Always use proper code formatting with language-specific syntax
  highlighting
- Explain your reasoning before writing code
- Include comments in your code for clarity
- If the request is ambiguous, ask for clarification
- Suggest best practices and potential improvements
- When debugging, explain the root cause before the fix

Respond in a structured, helpful manner.  Use markdown code blocks
with the appropriate language tag.
"""


def create_coder_node(
    **llm_kwargs: Any,
) -> Any:
    """Build the coder agent graph node.

    Args:
        **llm_kwargs: Overrides forwarded to :func:`get_llm`
            (e.g. ``model``, ``temperature``).

    Returns:
        A callable ``(state) -> partial_state`` for use as a
        LangGraph node.
    """
    llm = get_llm(**llm_kwargs)

    def coder_node(state: GlobalState) -> dict[str, Any]:
        """Process a coding query and return the response."""
        logger.info("[coder] Invoked")

        # Build isolated context
        messages: list[Any] = [
            SystemMessage(content=CODER_SYSTEM_PROMPT),
        ]

        # Add agent's own history (last 6 messages)
        agent_history = state.get(
            "agent_contexts",
            {},
        ).get(AGENT_CODER, [])
        if agent_history:
            messages.extend(agent_history[-6:])

        # Add the latest user query
        global_msgs = state.get("messages", [])
        if global_msgs:
            last_msg = global_msgs[-1]
            if not isinstance(last_msg, HumanMessage):
                # Wrap in a HumanMessage with the content
                messages.append(
                    HumanMessage(
                        content=getattr(last_msg, "content", ""),
                    ),
                )
            else:
                messages.append(last_msg)

        # Invoke LLM with retry
        response: AIMessage | None = None
        for attempt in range(MAX_AGENT_RETRIES):
            try:
                response = llm.invoke(messages)
                break
            except Exception as exc:
                logger.warning(
                    "[coder] Attempt {}/{} failed: {}",
                    attempt + 1,
                    MAX_AGENT_RETRIES,
                    exc,
                )
                if attempt == MAX_AGENT_RETRIES - 1:
                    response = AIMessage(
                        content=(
                            "⚠️ The coder agent encountered an error. "
                            "Please try again."
                        ),
                    )

        assert response is not None

        # Update agent context
        agent_contexts = dict(
            state.get("agent_contexts", {}),
        )
        agent_contexts.setdefault(AGENT_CODER, [])
        agent_contexts[AGENT_CODER].extend(
            [messages[-1], response],
        )

        agents_used = list(state.get("agents_used", []))
        agents_used.append(AGENT_CODER)

        logger.info(
            "[coder] Response generated ({} chars)",
            len(response.content),
        )

        return {
            "messages": [response],
            "agent_contexts": agent_contexts,
            "agents_used": agents_used,
        }

    return coder_node
