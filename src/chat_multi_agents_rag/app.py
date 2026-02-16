"""Chainlit application entry point.

Implements the chat UI with:
- Agent toggle buttons (Coder / Web Search / RAG ON/OFF)
- Settings panel (model, temperature, max tokens, tracing toggle)
- Streaming responses with step display
- Langfuse tracing integration

Launch with::

    chainlit run src/chat_multi_agents_rag/app.py -w
"""

import uuid
from typing import Any

import chainlit as cl
from langchain_core.messages import HumanMessage

from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.constants import (
    AGENT_CODER,
    AGENT_ICONS,
    AGENT_RAG,
    AGENT_WEB_SEARCH,
    ALL_AGENTS,
)
from chat_multi_agents_rag.core.logging import logger, setup_logging
from chat_multi_agents_rag.graph.builder import build_graph
from chat_multi_agents_rag.llm.provider import get_llm
from chat_multi_agents_rag.observability.langfuse_handler import (
    get_langfuse_handler,
)

# Initialise logging on module load
setup_logging(log_level=settings.log_level)


# ── Chat settings definition ────────────────────────────────────────

CHAT_SETTINGS = [
    cl.input_widget.TextInput(
        id="model",
        label="Model",
        initial=settings.default_model,
        description="OpenRouter / OpenAI model identifier",
    ),
    cl.input_widget.Slider(
        id="temperature",
        label="Temperature",
        initial=settings.default_temperature,
        min=0.0,
        max=2.0,
        step=0.1,
    ),
    cl.input_widget.Slider(
        id="max_tokens",
        label="Max Tokens",
        initial=settings.default_max_tokens,
        min=256,
        max=16384,
        step=256,
    ),
    cl.input_widget.Switch(
        id="langfuse_enabled",
        label="Enable Langfuse Tracing",
        initial=settings.langfuse_enabled,
    ),
]


# ── Helpers ──────────────────────────────────────────────────────────


def _agent_label(name: str, enabled: bool) -> str:
    """Build a human-readable label for an agent toggle button."""
    icon = AGENT_ICONS.get(name, "🤖")
    status = "ON ✅" if enabled else "OFF ❌"
    display_name = name.replace("_", " ").title()
    return f"{icon} {display_name}: {status}"


async def _send_agent_toggles() -> None:
    """Send (or resend) the agent toggle action buttons."""
    active: dict[str, bool] = cl.user_session.get(
        "active_agents",
        {},
    )
    actions = []
    for name in ALL_AGENTS:
        enabled = active.get(name, True)
        actions.append(
            cl.Action(
                name=f"toggle_{name}",
                label=_agent_label(name, enabled),
                description=f"Toggle {name} agent",
                payload={"agent": name},
            ),
        )
    await cl.Message(
        content="**Agent Controls** — click to toggle:",
        actions=actions,
    ).send()


# ── Lifecycle hooks ──────────────────────────────────────────────────


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialise session state and display the welcome UI."""
    session_id = str(uuid.uuid4())
    user_id = "default"

    # Default agent states (all ON)
    active_agents: dict[str, bool] = {name: True for name in ALL_AGENTS}

    # Store in session
    cl.user_session.set("session_id", session_id)
    cl.user_session.set("user_id", user_id)
    cl.user_session.set("active_agents", active_agents)
    cl.user_session.set("model", settings.default_model)
    cl.user_session.set(
        "temperature",
        settings.default_temperature,
    )
    cl.user_session.set(
        "max_tokens",
        settings.default_max_tokens,
    )
    cl.user_session.set(
        "langfuse_enabled",
        settings.langfuse_enabled,
    )

    # Show settings
    await cl.ChatSettings(CHAT_SETTINGS).send()

    # Welcome message
    await cl.Message(
        content=(
            "👋 **Welcome to Multi-Agent Chat!**\n\n"
            "I can route your questions to specialised agents:\n"
            f"- {AGENT_ICONS[AGENT_CODER]} **Coder** — "
            "code generation, debugging, review\n"
            f"- {AGENT_ICONS[AGENT_WEB_SEARCH]} **Web Search** — "
            "real-time web research with citations\n"
            f"- {AGENT_ICONS[AGENT_RAG]} **RAG** — "
            "document retrieval *(coming soon)*\n\n"
            "Use the toggles below to enable/disable agents, "
            "or adjust settings in the ⚙️ panel."
        ),
    ).send()

    # Send agent controls
    await _send_agent_toggles()

    logger.info(
        "Chat session started (session={})",
        session_id,
    )


@cl.on_settings_update
async def on_settings_update(
    new_settings: dict[str, Any],
) -> None:
    """Handle changes from the settings panel."""
    if "model" in new_settings:
        cl.user_session.set("model", new_settings["model"])
    if "temperature" in new_settings:
        cl.user_session.set(
            "temperature",
            new_settings["temperature"],
        )
    if "max_tokens" in new_settings:
        cl.user_session.set(
            "max_tokens",
            int(new_settings["max_tokens"]),
        )
    if "langfuse_enabled" in new_settings:
        cl.user_session.set(
            "langfuse_enabled",
            new_settings["langfuse_enabled"],
        )

    logger.info("Settings updated: {}", new_settings)
    await cl.Message(
        content="⚙️ Settings updated successfully.",
    ).send()


@cl.action_callback("toggle_coder")
@cl.action_callback("toggle_web_search")
@cl.action_callback("toggle_rag")
async def on_toggle_agent(action: cl.Action) -> None:
    """Toggle an agent ON/OFF."""
    agent_name = action.payload.get("agent", "")
    active: dict[str, bool] = cl.user_session.get(
        "active_agents",
        {},
    )
    active[agent_name] = not active.get(agent_name, True)
    cl.user_session.set("active_agents", active)

    status = "enabled" if active[agent_name] else "disabled"
    icon = AGENT_ICONS.get(agent_name, "🤖")

    logger.info(
        "Agent {} {} by user",
        agent_name,
        status,
    )

    await cl.Message(
        content=f"{icon} **{agent_name.replace('_', ' ').title()}** "
        f"agent {status}.",
    ).send()

    # Resend updated toggles
    await _send_agent_toggles()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Process an incoming user message through the agent graph.

    Uses LangGraph's ``interrupt_before`` on the coder node so that
    the user must approve before code generation runs.
    """
    session_id: str = cl.user_session.get(
        "session_id",
        "unknown",
    )
    user_id: str = cl.user_session.get("user_id", "default")
    active_agents: dict[str, bool] = cl.user_session.get(
        "active_agents",
        {n: True for n in ALL_AGENTS},
    )
    model: str = cl.user_session.get(
        "model",
        settings.default_model,
    )
    temperature: float = cl.user_session.get(
        "temperature",
        settings.default_temperature,
    )
    max_tokens: int = cl.user_session.get(
        "max_tokens",
        settings.default_max_tokens,
    )
    langfuse_on: bool = cl.user_session.get(
        "langfuse_enabled",
        False,
    )

    logger.info(
        "User message: {} (session={})",
        message.content[:100],
        session_id,
    )

    # Build LLM with current settings
    llm = get_llm(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=False,
    )

    # Build graph — interrupt before the coder agent for approval
    graph = build_graph(
        llm=llm,
        active_agents=active_agents,
        interrupt_before_agents=[AGENT_CODER],
    )

    # Prepare initial state
    initial_state = {
        "messages": [HumanMessage(content=message.content)],
        "next_agent": "",
        "loop_count": 0,
        "initial_query": message.content,
        "agents_used": [],
        "agent_contexts": {},
        "final_answer": "",
        "active_agents": active_agents,
    }

    # Prepare Langfuse callback
    callbacks: list[Any] = []
    if langfuse_on:
        handler = get_langfuse_handler(
            session_id=session_id,
            user_id=user_id,
            tags=[f"model:{model}"],
            metadata={
                "active_agents": active_agents,
                "temperature": temperature,
            },
        )
        if handler:
            callbacks.append(handler)

    # Config with thread_id for checkpointer
    thread_id = cl.user_session.get("session_id", "default")
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
    }
    if callbacks:
        config["callbacks"] = callbacks

    try:
        final_response = await _run_graph_with_approval(
            graph, initial_state, config,
        )

        if final_response:
            await cl.Message(content=final_response).send()
        else:
            await cl.Message(
                content=(
                    "I wasn't able to generate a response. "
                    "Please try again or adjust your agent "
                    "settings."
                ),
            ).send()

    except Exception as exc:
        logger.error(
            "Graph execution error: {}",
            exc,
            exc_info=True,
        )
        await cl.Message(
            content=(
                f"❌ An error occurred: {exc!s}\n\n"
                "Please check your API keys and try again."
            ),
        ).send()


async def _run_graph_with_approval(
    graph: Any,
    initial_state: dict[str, Any],
    config: dict[str, Any],
) -> str:
    """Run the graph, pausing for human approval at interrupt points.

    When the graph hits an ``interrupt_before`` node (coder), we
    show an approval dialog via Chainlit.  If the user approves,
    we resume the graph; otherwise we cancel.

    Args:
        graph: Compiled LangGraph with checkpointer.
        initial_state: Initial graph state dict.
        config: LangGraph config (must include thread_id).

    Returns:
        The final response text, or empty string.
    """
    final_response = ""

    # ── Phase 1: run until first interrupt or completion ──────
    async for event in graph.astream_events(
        initial_state,
        config=config,
        version="v2",
    ):
        final_response = _extract_response(event, final_response)

    # ── Check for interrupts ─────────────────────────────────
    snapshot = graph.get_state(config)
    while snapshot.next:
        # The graph is paused before one of the interrupt nodes
        paused_node = snapshot.next[0]
        icon = AGENT_ICONS.get(paused_node, "🤖")
        display_name = paused_node.replace("_", " ").title()

        logger.info(
            "[app] Graph paused before '{}', awaiting approval",
            paused_node,
        )

        # Ask the user for approval
        approval = await cl.AskActionMessage(
            content=(
                f"{icon} The **{display_name}** agent wants to "
                f"process your request.\n\n"
                f"Do you want to proceed?"
            ),
            actions=[
                cl.Action(
                    name="approve",
                    label="✅ Approve",
                    payload={"action": "approve"},
                ),
                cl.Action(
                    name="reject",
                    label="❌ Reject",
                    payload={"action": "reject"},
                ),
            ],
        ).send()

        if not approval or approval.get("payload", {}).get(
            "action",
        ) != "approve":
            # User rejected — cancel the execution
            await cl.Message(
                content=(
                    f"🚫 **{display_name}** execution cancelled."
                ),
            ).send()
            return final_response

        # User approved — show a step and resume the graph
        await cl.Message(
            content=(
                f"{icon} **{display_name}** approved — "
                f"running agent..."
            ),
        ).send()

        # Resume the graph (pass None to continue from checkpoint)
        async for event in graph.astream_events(
            None,
            config=config,
            version="v2",
        ):
            final_response = _extract_response(
                event, final_response,
            )

        # Check for more interrupts
        snapshot = graph.get_state(config)

    return final_response


def _extract_response(
    event: dict[str, Any],
    current_response: str,
) -> str:
    """Extract the latest agent response from a stream event.

    Args:
        event: An astream_events event dict.
        current_response: The current accumulated response.

    Returns:
        Updated response string.
    """
    kind = event.get("event", "")
    name = event.get("name", "")

    if kind == "on_chain_end" and name in (
        ALL_AGENTS + ["supervisor"]
    ):
        output = event.get("data", {}).get("output", {})
        if isinstance(output, dict):
            msgs = output.get("messages", [])
            if msgs:
                content = getattr(msgs[-1], "content", "")
                if content:
                    return content
    return current_response
