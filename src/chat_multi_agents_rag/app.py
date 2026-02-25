"""Chainlit application entry point.

Implements the chat UI with:
- Multi-turn conversations (persistent graph state across messages)
- Conversation history (SQLite storage with load/save)
- Agent toggle buttons (Coder / Web Search / RAG ON/OFF)
- Settings panel (model, temperature, max tokens, tracing toggle)
- Streaming responses with token-by-token display
- Code execution approval (interrupt before code_executor)
- Langfuse tracing integration

Launch with::

    chainlit run src/chat_multi_agents_rag/app.py -w
"""

import uuid
from typing import Any

import chainlit as cl
from chainlit.types import ThreadDict
from langchain_core.messages import HumanMessage

from chat_multi_agents_rag.core.chainlit_data_layer import (
    SQLiteDataLayer,
)
from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.constants import (
    AGENT_CODE_EXECUTOR,
    AGENT_CODER,
    AGENT_ICONS,
    AGENT_RAG,
    AGENT_WEB_SEARCH,
    ALL_AGENTS,
)
from chat_multi_agents_rag.core.conversation_store import (
    ConversationStore,
)
from chat_multi_agents_rag.core.logging import logger, setup_logging
from chat_multi_agents_rag.graph.builder import build_graph
from chat_multi_agents_rag.llm.provider import get_llm
from chat_multi_agents_rag.observability.langfuse_handler import (
    get_langfuse_handler,
)

# Initialise logging on module load
setup_logging(log_level=settings.log_level)

# Shared conversation store (SQLite, one per process)
_conversation_store = ConversationStore()

# ── Register Chainlit data layer (enables sidebar) ──────────────────
cl_data_layer = SQLiteDataLayer()
cl.data._data_layer = cl_data_layer


# ── Authentication (required for sidebar) ───────────────────────────


@cl.password_auth_callback
def auth_callback(
    username: str,
    password: str,   # noqa: ARG001
) -> cl.User | None:
    """Simple auth — accepts any username/password.

    Override this with real authentication as needed.
    """
    return cl.User(
        identifier=username,
        display_name=username,
        metadata={"provider": "credentials"},
    )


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





def _build_graph_for_session() -> Any:
    """Build (or rebuild) the graph for the current session settings."""
    model: str = cl.user_session.get(
        "model", settings.default_model,
    )
    temperature: float = cl.user_session.get(
        "temperature", settings.default_temperature,
    )
    max_tokens: int = cl.user_session.get(
        "max_tokens", settings.default_max_tokens,
    )
    active_agents: dict[str, bool] = cl.user_session.get(
        "active_agents", {n: True for n in ALL_AGENTS},
    )

    llm = get_llm(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=True,
    )

    # Get or create a shared checkpointer for this session
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = cl.user_session.get("checkpointer")
    if checkpointer is None:
        checkpointer = MemorySaver()
        cl.user_session.set("checkpointer", checkpointer)

    graph = build_graph(
        llm=llm,
        active_agents=active_agents,
        interrupt_before_agents=[AGENT_CODE_EXECUTOR],
        checkpointer=checkpointer,
    )
    cl.user_session.set("graph", graph)
    return graph


# ── Lifecycle hooks ──────────────────────────────────────────────────


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialise session state and display the welcome UI."""
    session_id = str(uuid.uuid4())
    thread_id = str(uuid.uuid4())
    user_id = "default"

    # Default agent states (all ON)
    active_agents: dict[str, bool] = {
        name: True for name in ALL_AGENTS
    }

    # Store in session
    cl.user_session.set("session_id", session_id)
    cl.user_session.set("thread_id", thread_id)
    cl.user_session.set("user_id", user_id)
    cl.user_session.set("active_agents", active_agents)
    cl.user_session.set("model", settings.default_model)
    cl.user_session.set(
        "temperature", settings.default_temperature,
    )
    cl.user_session.set(
        "max_tokens", settings.default_max_tokens,
    )
    cl.user_session.set(
        "langfuse_enabled", settings.langfuse_enabled,
    )
    cl.user_session.set("message_count", 0)

    # Build graph
    _build_graph_for_session()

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
            "💬 This is a **conversation** — you can give follow-up "
            "instructions on any response!\n\n"
            "📂 Use the **sidebar** to browse past conversations.\n"
            "Use the toggles below to enable/disable agents, "
            "or adjust settings in the ⚙️ panel."
        ),
    ).send()

    # Send agent controls
    await _send_agent_toggles()

    logger.info(
        "Chat session started (session={}, thread={})",
        session_id,
        thread_id,
    )


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict) -> None:
    """Invoked when the user clicks a past conversation in the sidebar.

    Restores the session state and builds the graph checkpointer
    so the conversation can continue.
    """
    session_id = str(uuid.uuid4())
    thread_id = thread["id"]
    user_id = thread.get("userId", "default")

    # Default settings (you might want to load these from thread metadata)
    active_agents: dict[str, bool] = {
        name: True for name in ALL_AGENTS
    }

    cl.user_session.set("session_id", session_id)
    cl.user_session.set("thread_id", thread_id)
    cl.user_session.set("user_id", user_id)
    cl.user_session.set("active_agents", active_agents)
    cl.user_session.set("model", settings.default_model)
    cl.user_session.set(
        "temperature", settings.default_temperature,
    )
    cl.user_session.set(
        "max_tokens", settings.default_max_tokens,
    )
    cl.user_session.set(
        "langfuse_enabled", settings.langfuse_enabled,
    )
    # Count existing messages for turn tracking
    cl.user_session.set("message_count", len(thread.get("steps", [])))

    # Rebuild graph checkpointer
    _build_graph_for_session()

    logger.info(
        "Chat resumed from sidebar (session={}, thread={})",
        session_id,
        thread_id,
    )

    await _send_agent_toggles()


@cl.on_settings_update
async def on_settings_update(
    new_settings: dict[str, Any],
) -> None:
    """Handle changes from the settings panel."""
    if "model" in new_settings:
        cl.user_session.set("model", new_settings["model"])
    if "temperature" in new_settings:
        cl.user_session.set(
            "temperature", new_settings["temperature"],
        )
    if "max_tokens" in new_settings:
        cl.user_session.set(
            "max_tokens", int(new_settings["max_tokens"]),
        )
    if "langfuse_enabled" in new_settings:
        cl.user_session.set(
            "langfuse_enabled",
            new_settings["langfuse_enabled"],
        )

    # Rebuild graph with new settings
    _build_graph_for_session()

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
        "active_agents", {},
    )
    active[agent_name] = not active.get(agent_name, True)
    cl.user_session.set("active_agents", active)

    # Rebuild graph with new agent config
    _build_graph_for_session()

    status = "enabled" if active[agent_name] else "disabled"
    icon = AGENT_ICONS.get(agent_name, "🤖")

    logger.info(
        "Agent {} {} by user", agent_name, status,
    )

    await cl.Message(
        content=f"{icon} **{agent_name.replace('_', ' ').title()}** "
        f"agent {status}.",
    ).send()

    # Resend updated toggles
    await _send_agent_toggles()


@cl.action_callback("new_conversation")
async def on_new_conversation(
    action: cl.Action,  # noqa: ARG001
) -> None:
    """Start a fresh conversation thread."""
    thread_id = str(uuid.uuid4())
    cl.user_session.set("thread_id", thread_id)
    cl.user_session.set("message_count", 0)

    # Reset checkpointer for fresh state
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    cl.user_session.set("checkpointer", checkpointer)

    # Rebuild graph
    _build_graph_for_session()

    # Create new conversation
    _conversation_store.create_conversation(
        thread_id=thread_id,
    )

    await cl.Message(
        content="📝 **Nouvelle conversation démarrée !**\n"
        "Posez votre question.",
    ).send()
    logger.info("New conversation started (thread={})", thread_id)


@cl.action_callback("load_conversation")
async def on_load_conversation(
    action: cl.Action,  # noqa: ARG001
) -> None:
    """Show a list of past conversations to load."""
    conversations = _conversation_store.list_conversations(limit=10)

    if not conversations:
        await cl.Message(
            content="📂 Aucune conversation sauvegardée.",
        ).send()
        return

    # Build action buttons for each conversation
    actions = []
    for convo in conversations:
        title = convo["title"] or convo["preview"][:40] or "Sans titre"
        date = convo["updated_at"][:10]
        actions.append(
            cl.Action(
                name="select_conversation",
                label=f"💬 {title} ({date})",
                description=f"Load conversation {convo['thread_id']}",
                payload={"thread_id": convo["thread_id"]},
            ),
        )

    await cl.Message(
        content="📂 **Conversations sauvegardées** — "
        "sélectionnez pour charger :",
        actions=actions,
    ).send()


@cl.action_callback("select_conversation")
async def on_select_conversation(action: cl.Action) -> None:
    """Load a past conversation and display its messages."""
    old_thread_id = action.payload.get("thread_id", "")
    convo = _conversation_store.load_conversation(old_thread_id)

    if not convo:
        await cl.Message(
            content="❌ Conversation introuvable.",
        ).send()
        return

    # Start a new thread but display old messages
    new_thread_id = str(uuid.uuid4())
    cl.user_session.set("thread_id", new_thread_id)
    cl.user_session.set("message_count", 0)

    # Reset checkpointer
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    cl.user_session.set("checkpointer", checkpointer)
    _build_graph_for_session()

    # Create new DB conversation
    _conversation_store.create_conversation(
        thread_id=new_thread_id,
        title=convo.get("title", ""),
    )

    # Display previous messages in the chat
    title = convo.get("title", "Conversation")
    await cl.Message(
        content=f"📂 **Conversation chargée : {title}**\n"
        "*(Historique ci-dessous)*",
    ).send()

    for msg in convo.get("messages", []):
        role = msg["role"]
        content = msg["content"]
        agent = msg.get("agent_name")

        if role == "human":
            await cl.Message(
                content=f"**Vous :** {content}",
            ).send()
        else:
            prefix = f"**{agent or 'Agent'}** : " if agent else ""
            await cl.Message(
                content=f"{prefix}{content}",
            ).send()

        # Re-save into the new conversation
        _conversation_store.save_message(
            thread_id=new_thread_id,
            role=role,
            content=content,
            agent_name=agent,
        )

    await cl.Message(
        content="💬 **Continuez la conversation ci-dessous.**",
    ).send()

    logger.info(
        "Loaded conversation {} as new thread {}",
        old_thread_id,
        new_thread_id,
    )


# ── Main message handler ────────────────────────────────────────────


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Process an incoming user message through the agent graph.

    Supports multi-turn conversations by reusing the same graph
    and thread_id across messages.  Uses streaming for real-time
    token display.
    """
    session_id: str = cl.user_session.get(
        "session_id", "unknown",
    )
    user_id: str = cl.user_session.get("user_id", "default")
    thread_id: str = cl.user_session.get("thread_id", "default")
    message_count: int = cl.user_session.get("message_count", 0)
    langfuse_on: bool = cl.user_session.get(
        "langfuse_enabled", False,
    )
    model: str = cl.user_session.get(
        "model", settings.default_model,
    )
    active_agents: dict[str, bool] = cl.user_session.get(
        "active_agents", {n: True for n in ALL_AGENTS},
    )

    logger.info(
        "User message: {} (session={}, thread={}, turn={})",
        message.content[:100],
        session_id,
        thread_id,
        message_count + 1,
    )

    # Save user message to DB
    if message_count == 0:
        # Create conversation in DB right before saving the first message
        title = message.content[:60].strip()
        if len(message.content) > 60:
            title += "…"
        _conversation_store.create_conversation(
            thread_id=thread_id,
            title=title,
            metadata={"model": model},
        )

    _conversation_store.save_message(
        thread_id=thread_id,
        role="human",
        content=message.content,
    )

    # Get or rebuild graph
    graph = cl.user_session.get("graph")
    if graph is None:
        graph = _build_graph_for_session()

    # Prepare input — multi-turn: just send the new message
    input_state: dict[str, Any]
    if message_count == 0:
        # First message: full initial state
        input_state = {
            "messages": [HumanMessage(content=message.content)],
            "next_agent": "",
            "loop_count": 0,
            "initial_query": message.content,
            "agents_used": [],
            "agent_contexts": {},
            "final_answer": "",
            "active_agents": active_agents,
            "pending_code": [],
        }
    else:
        # Follow-up: only new message (graph has state)
        input_state = {
            "messages": [HumanMessage(content=message.content)],
            "loop_count": 0,  # Reset loop count for new turn
            "pending_code": [],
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
            },
        )
        if handler:
            callbacks.append(handler)

    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
    }
    if callbacks:
        config["callbacks"] = callbacks

    try:
        final_response = await _run_graph_with_streaming(
            graph, input_state, config,
        )

        if final_response:
            # Save AI response to DB
            _conversation_store.save_message(
                thread_id=thread_id,
                role="ai",
                content=final_response,
            )
        else:
            await cl.Message(
                content=(
                    "I wasn't able to generate a response. "
                    "Please try again or adjust your agent "
                    "settings."
                ),
            ).send()

        # Increment message count
        cl.user_session.set(
            "message_count", message_count + 1,
        )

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


# ── Graph execution with streaming and approval ──────────────────────


async def _run_graph_with_streaming(
    graph: Any,
    input_state: dict[str, Any],
    config: dict[str, Any],
) -> str:
    """Run the graph with streaming output and interrupt handling.

    Streams tokens to the Chainlit UI in real-time using
    ``astream_events``.  Handles ``interrupt_before`` on the
    ``code_executor`` node by showing the generated code for
    user approval.

    Args:
        graph: Compiled LangGraph with checkpointer.
        input_state: Initial or follow-up graph state.
        config: LangGraph config (must include thread_id).

    Returns:
        The final response text, or empty string.
    """
    final_response = ""
    streaming_msg: cl.Message | None = None
    current_agent: str = ""

    # ── Phase 1: stream until interrupt or completion ─────────
    async for event in graph.astream_events(
        input_state, config=config, version="v2",
    ):
        kind = event.get("event", "")
        name = event.get("name", "")

        # Token-level streaming
        if kind == "on_chat_model_stream":
            chunk = event.get("data", {}).get("chunk")
            if chunk:
                token = getattr(chunk, "content", "")
                if token:
                    if streaming_msg is None:
                        # Detect which agent is streaming
                        parent_ids = event.get(
                            "parent_ids", [],
                        )
                        tags = event.get("tags", [])
                        agent_name = _detect_agent(
                            name, tags, parent_ids,
                        )
                        if agent_name != current_agent:
                            # Finalize previous message
                            if streaming_msg is not None:
                                await streaming_msg.update()
                            current_agent = agent_name
                            icon = AGENT_ICONS.get(
                                agent_name, "🤖",
                            )
                            display = agent_name.replace(
                                "_", " ",
                            ).title()
                            streaming_msg = cl.Message(
                                content="",
                                author=f"{icon} {display}",
                            )
                            await streaming_msg.send()

                    await streaming_msg.stream_token(token)

        # Chain end — capture final response
        if kind == "on_chain_end" and name in (
            ALL_AGENTS + ["supervisor"]
        ):
            output = event.get("data", {}).get("output", {})
            if isinstance(output, dict):
                msgs = output.get("messages", [])
                if msgs:
                    content = getattr(
                        msgs[-1], "content", "",
                    )
                    if content:
                        final_response = content

    # Finalize any open streaming message
    if streaming_msg is not None:
        await streaming_msg.update()
        streaming_msg = None

    # ── Phase 2: handle interrupts ───────────────────────────
    snapshot = graph.get_state(config)
    while snapshot.next:
        paused_node = snapshot.next[0]
        icon = AGENT_ICONS.get(paused_node, "🤖")
        display_name = paused_node.replace("_", " ").title()

        logger.info(
            "[app] Graph paused before '{}', awaiting approval",
            paused_node,
        )

        # If paused before code_executor, show the code
        if paused_node == AGENT_CODE_EXECUTOR:
            approval = await _ask_code_approval(snapshot)
        else:
            approval = await cl.AskActionMessage(
                content=(
                    f"{icon} The **{display_name}** agent wants "
                    f"to process your request.\n\n"
                    f"Do you want to proceed?"
                ),
                actions=[
                    cl.Action(
                        name="approve",
                        label="✅ Approuver",
                        payload={"action": "approve"},
                    ),
                    cl.Action(
                        name="reject",
                        label="❌ Rejeter",
                        payload={"action": "reject"},
                    ),
                ],
            ).send()

        if not approval or approval.get(
            "payload", {},
        ).get("action") != "approve":
            await cl.Message(
                content=(
                    f"🚫 **{display_name}** execution cancelled."
                ),
            ).send()
            return final_response

        # Approved — resume graph with streaming
        await cl.Message(
            content=(
                f"{icon} **{display_name}** approved — "
                f"running..."
            ),
        ).send()

        async for event in graph.astream_events(
            None, config=config, version="v2",
        ):
            kind = event.get("event", "")
            name = event.get("name", "")

            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk:
                    token = getattr(chunk, "content", "")
                    if token:
                        if streaming_msg is None:
                            streaming_msg = cl.Message(
                                content="",
                                author=f"{icon} {display_name}",
                            )
                            await streaming_msg.send()
                        await streaming_msg.stream_token(token)

            if kind == "on_chain_end" and name in (
                ALL_AGENTS
                + ["supervisor", AGENT_CODE_EXECUTOR]
            ):
                output = event.get("data", {}).get(
                    "output", {},
                )
                if isinstance(output, dict):
                    msgs = output.get("messages", [])
                    if msgs:
                        content = getattr(
                            msgs[-1], "content", "",
                        )
                        if content:
                            final_response = content

        if streaming_msg is not None:
            await streaming_msg.update()
            streaming_msg = None

        snapshot = graph.get_state(config)

    # If we have a final response but didn't stream it
    # (non-streaming path or result from code_executor),
    # display it now
    if final_response and streaming_msg is None:
        # Check if this wasn't already displayed via streaming
        await cl.Message(content=final_response).send()

    return final_response


async def _ask_code_approval(
    snapshot: Any,
) -> dict[str, Any] | None:
    """Show pending code blocks and ask for approval.

    Args:
        snapshot: LangGraph state snapshot at the interrupt point.

    Returns:
        The user's action response, or None.
    """
    state = snapshot.values
    pending_code: list[dict[str, str]] = state.get(
        "pending_code", [],
    )

    if not pending_code:
        # No code to review — auto-approve
        return {"payload": {"action": "approve"}}

    # Build the code display
    code_display = "⚡ **Code à exécuter — Revue requise :**\n\n"
    for i, block in enumerate(pending_code):
        lang = block.get("language", "python")
        code = block.get("code", "")
        code_display += (
            f"**Bloc {i + 1}** ({lang}) :\n"
            f"```{lang}\n{code}\n```\n\n"
        )

    code_display += (
        "Voulez-vous exécuter ce code dans le sandbox ?"
    )

    return await cl.AskActionMessage(
        content=code_display,
        actions=[
            cl.Action(
                name="approve",
                label="✅ Exécuter le code",
                payload={"action": "approve"},
            ),
            cl.Action(
                name="reject",
                label="❌ Rejeter l'exécution",
                payload={"action": "reject"},
            ),
        ],
    ).send()


def _detect_agent(
    name: str,
    tags: list[str],
    parent_ids: list[str],   # noqa: ARG001
) -> str:
    """Detect which agent is producing a streaming event.

    Args:
        name: Event name.
        tags: Event tags.
        parent_ids: Parent run IDs.

    Returns:
        Agent name string.
    """
    # Check tags for agent identifiers
    for tag in tags:
        for agent in ALL_AGENTS:
            if agent in tag:
                return agent

    # Check event name
    name_lower = name.lower()
    for agent in ALL_AGENTS:
        if agent in name_lower:
            return agent

    return "assistant"
