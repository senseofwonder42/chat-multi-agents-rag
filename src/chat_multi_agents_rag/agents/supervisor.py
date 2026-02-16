"""Supervisor agent — orchestrates routing between specialist agents.

The supervisor analyses the user's query, decides which agent should
handle it, and aggregates responses when the task is complete.  It
tries structured output first and falls back to JSON-in-prompt parsing
for models that don't support OpenAI's ``response_format``.
"""

import json
import re
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from pydantic import BaseModel, Field

from chat_multi_agents_rag.agents.base import clean_message_for_llm
from chat_multi_agents_rag.agents.state import GlobalState
from chat_multi_agents_rag.core.constants import (
    AGENT_CODER,
    AGENT_RAG,
    AGENT_WEB_SEARCH,
    FINISH,
    MAX_SUPERVISOR_LOOPS,
)
from chat_multi_agents_rag.core.display import (
    display_routing_decision,
)
from chat_multi_agents_rag.core.logging import logger

# ── Structured output for routing ────────────────────────────────────


class SupervisorDecision(BaseModel):
    """Structured output produced by the supervisor LLM.

    Attributes:
        next_agent: The agent to route to, or ``FINISH`` if the task
            is complete.
        reasoning: Brief explanation of the routing decision.
    """

    next_agent: str = Field(
        description=(
            "The agent to delegate to. Must be one of the "
            "available agent names, or 'FINISH' if the task "
            "is complete."
        ),
    )
    reasoning: str = Field(
        description="Brief explanation of the routing decision.",
    )


def _build_supervisor_prompt(
    active_agents: dict[str, bool],
    *,
    json_mode: bool = False,
) -> str:
    """Generate the supervisor system prompt dynamically.

    Args:
        active_agents: Mapping of agent name → enabled flag.
        json_mode: If True, append explicit JSON formatting
            instructions for models that don't support structured
            output natively.

    Returns:
        A formatted system prompt string.
    """
    enabled = [name for name, on in active_agents.items() if on]

    agent_descriptions = []
    for name in enabled:
        if name == AGENT_CODER:
            agent_descriptions.append(
                "- **coder**: Handles programming tasks — code "
                "generation, debugging, review, explanations",
            )
        elif name == AGENT_WEB_SEARCH:
            agent_descriptions.append(
                "- **web_search**: Performs real-time web searches, "
                "current events, factual queries with citations",
            )
        elif name == AGENT_RAG:
            agent_descriptions.append(
                "- **rag**: Document retrieval and analysis "
                "(currently placeholder)",
            )

    agents_list = "\n".join(agent_descriptions)
    agent_names = ", ".join(enabled)

    prompt = f"""\
You are a supervisor coordinating a team of specialist agents.

Available agents:
{agents_list}

Your job:
1. Analyse the user's query and conversation history
2. Decide which agent should handle the current request
3. If an agent has already responded and the task is complete, \
return FINISH

Rules:
- Route coding/programming questions to **coder**
- Route web search / current events / factual questions to \
**web_search**
- Route document / file analysis questions to **rag**
- If no agent is suitable or the task is done, return **FINISH**
- Do NOT call FINISH as a tool — it is a routing decision
- You must choose exactly one of: {agent_names}, FINISH
- Consider what agents have already been used to avoid redundancy
- If an agent just gave a good answer, route to FINISH
"""

    if json_mode:
        prompt += f"""
You MUST respond with ONLY a JSON object, no other text.
The JSON must have exactly these two fields:
- "next_agent": one of {agent_names}, FINISH
- "reasoning": brief explanation of your choice

Example response:
{{"next_agent": "coder", "reasoning": "The user asked a coding question"}}
"""
    else:
        prompt += "\nRespond with your decision in the structured format.\n"

    return prompt


def _parse_decision_from_text(
    text: str,
    valid_agents: list[str],
) -> SupervisorDecision:
    """Extract a routing decision from free-form LLM text.

    Tries JSON parsing first, then regex fallback.

    Args:
        text: Raw LLM response text.
        valid_agents: List of valid agent names.

    Returns:
        A parsed ``SupervisorDecision``.

    Raises:
        ValueError: If no valid decision can be extracted.
    """
    # Try to find JSON in the response
    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return SupervisorDecision(
                next_agent=data.get("next_agent", FINISH),
                reasoning=data.get("reasoning", ""),
            )
        except (json.JSONDecodeError, KeyError):
            pass

    # Regex fallback: look for agent names in text
    text_lower = text.lower()
    for agent in valid_agents:
        if agent in text_lower:
            return SupervisorDecision(
                next_agent=agent,
                reasoning=text[:200],
            )

    # Default to FINISH
    return SupervisorDecision(
        next_agent=FINISH,
        reasoning=text[:200] if text else "No decision extracted",
    )


def create_supervisor_node(
    llm: Any,
) -> Any:
    """Build the supervisor graph node.

    Tries ``with_structured_output`` first. If the model doesn't
    support it, falls back to JSON-in-prompt parsing.

    Args:
        llm: The LLM instance to use for routing decisions.

    Returns:
        A callable ``(state) -> partial_state`` for LangGraph.
    """
    # Try to bind structured output; some models don't support it
    structured_llm: Any = None
    try:
        structured_llm = llm.with_structured_output(
            SupervisorDecision,
        )
    except Exception:
        logger.info(
            "[supervisor] Structured output not supported, "
            "using JSON-in-prompt fallback",
        )

    def supervisor_node(
        state: GlobalState,
    ) -> dict[str, Any]:
        """Analyse state and decide the next step."""
        loop_count = state.get("loop_count", 0)
        logger.info(
            "[supervisor] Loop {}/{}",
            loop_count + 1,
            MAX_SUPERVISOR_LOOPS,
        )

        # Anti-loop guard
        if loop_count >= MAX_SUPERVISOR_LOOPS:
            logger.warning(
                "[supervisor] Max loops reached — forcing FINISH",
            )
            return {
                "next_agent": FINISH,
                "loop_count": loop_count + 1,
            }

        active_agents = state.get(
            "active_agents",
            {
                AGENT_CODER: True,
                AGENT_WEB_SEARCH: True,
                AGENT_RAG: True,
            },
        )

        # If no agents are enabled, finish immediately
        if not any(active_agents.values()):
            logger.warning(
                "[supervisor] No agents enabled — FINISH",
            )
            fallback = AIMessage(
                content=(
                    "No agents are currently enabled. Please "
                    "enable at least one agent using the toggle "
                    "buttons."
                ),
            )
            return {
                "messages": [fallback],
                "next_agent": FINISH,
                "loop_count": loop_count + 1,
            }

        enabled_agents = [
            n for n, on in active_agents.items() if on
        ]

        # ── Attempt 1: structured output ─────────────────────
        decision: SupervisorDecision | None = None

        if structured_llm is not None:
            system_prompt = _build_supervisor_prompt(
                active_agents, json_mode=False,
            )
            supervisor_messages = _build_messages(
                system_prompt, state,
            )
            try:
                decision = structured_llm.invoke(
                    supervisor_messages,
                )
            except Exception as exc:
                logger.warning(
                    "[supervisor] Structured output failed "
                    "({}), falling back to JSON-in-prompt",
                    exc,
                )

        # ── Attempt 2: JSON-in-prompt fallback ───────────────
        if decision is None:
            system_prompt = _build_supervisor_prompt(
                active_agents, json_mode=True,
            )
            supervisor_messages = _build_messages(
                system_prompt, state,
            )
            try:
                raw_response = llm.invoke(supervisor_messages)
                raw_text = getattr(
                    raw_response, "content", "",
                )
                decision = _parse_decision_from_text(
                    raw_text, enabled_agents,
                )
            except Exception as exc:
                logger.error(
                    "[supervisor] Both methods failed: {}",
                    exc,
                )
                return {
                    "next_agent": FINISH,
                    "loop_count": loop_count + 1,
                    "final_answer": (
                        "I encountered an error while processing "
                        "your request. Please try again."
                    ),
                }

        next_agent = decision.next_agent
        reasoning = decision.reasoning

        display_routing_decision(next_agent, reasoning)
        logger.info(
            "[supervisor] Decision: {} — {}",
            next_agent,
            reasoning,
        )

        # Validate the routing decision
        valid_choices = enabled_agents + [FINISH]
        if next_agent not in valid_choices:
            logger.warning(
                "[supervisor] Invalid choice '{}', "
                "falling back to FINISH",
                next_agent,
            )
            next_agent = FINISH

        result: dict[str, Any] = {
            "next_agent": next_agent,
            "loop_count": loop_count + 1,
        }

        # Store initial query on first loop
        if loop_count == 0:
            global_msgs = state.get("messages", [])
            if global_msgs:
                result["initial_query"] = getattr(
                    global_msgs[-1],
                    "content",
                    "",
                )

        return result

    return supervisor_node


def _build_messages(
    system_prompt: str,
    state: GlobalState,
) -> list[BaseMessage]:
    """Build the message list for the supervisor LLM call.

    Args:
        system_prompt: The system prompt to use.
        state: Current graph state.

    Returns:
        List of messages for the LLM call.
    """
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
    ]
    for msg in state.get("messages", []):
        cleaned = clean_message_for_llm(msg)
        if cleaned is not None:
            messages.append(cleaned)

    agents_used = state.get("agents_used", [])
    if agents_used:
        messages.append(
            SystemMessage(
                content=(
                    "Agents already used in this workflow: "
                    f"{', '.join(agents_used)}"
                ),
            ),
        )

    return messages
