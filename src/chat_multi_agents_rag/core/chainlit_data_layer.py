"""Custom Chainlit data layer backed by SQLite.

Implements ``BaseDataLayer`` so that Chainlit renders a native sidebar
with conversation history.  All persistence goes through our existing
:class:`~chat_multi_agents_rag.core.conversation_store.ConversationStore`.

.. note::

   Chainlit requires **authentication** to display the sidebar.
   A simple password-based login is added in ``app.py``.
"""


import chainlit.data as cl_data
from chainlit.element import Element, ElementDict
from chainlit.step import StepDict
from chainlit.types import (
    Feedback,
    PaginatedResponse,
    Pagination,
    ThreadDict,
    ThreadFilter,
)
from chainlit.user import PersistedUser, User

from chat_multi_agents_rag.core.conversation_store import (
    ConversationStore,
)
from chat_multi_agents_rag.core.logging import logger


class SQLiteDataLayer(cl_data.BaseDataLayer):
    """Chainlit data layer that stores conversations in SQLite.

    Wraps :class:`ConversationStore` and translates between
    Chainlit's ``ThreadDict`` / ``StepDict`` types and our schema.
    """

    def __init__(self) -> None:
        self.store = ConversationStore()

    # ── Users ────────────────────────────────────────────────────

    async def get_user(
        self, identifier: str,
    ) -> PersistedUser | None:
        """Return a persisted user (simple in-memory stub)."""
        return PersistedUser(
            id=identifier,
            createdAt="",
            identifier=identifier,
        )

    async def create_user(
        self, user: User,
    ) -> PersistedUser | None:
        """Create a persisted user (stub — always succeeds)."""
        return PersistedUser(
            id=user.identifier,
            createdAt="",
            identifier=user.identifier,
        )

    # ── Threads (conversations) ──────────────────────────────────

    async def list_threads(
        self,
        pagination: Pagination,
        filters: ThreadFilter,
    ) -> PaginatedResponse[ThreadDict]:
        """List conversations for the sidebar.

        Args:
            pagination: Page size and cursor.
            filters: Optional search/user filters.

        Returns:
            Paginated list of ``ThreadDict`` for the sidebar UI.
        """
        conversations = self.store.list_conversations(
            limit=pagination.first or 20,
        )

        threads: list[ThreadDict] = []
        for conv in conversations:
            # Apply search filter if present
            search = getattr(filters, "search", None)
            if search:
                title = (conv.get("title", "") or "").lower()
                preview = (
                    conv.get("preview", "") or ""
                ).lower()
                if (
                    search.lower() not in title
                    and search.lower() not in preview
                ):
                    continue

            threads.append(
                ThreadDict(
                    id=conv["thread_id"],
                    createdAt=conv["created_at"],
                    name=conv["title"] or "Sans titre",
                    userId=filters.userId or "default",
                    userIdentifier=(
                        filters.userId or "default"
                    ),
                    tags=[],
                    metadata={},
                    steps=[],
                    elements=[],
                ),
            )

        return PaginatedResponse(
            data=threads,
            pageInfo={
                "hasNextPage": False,
                "startCursor": None,
                "endCursor": None,
            },
        )

    async def get_thread(
        self, thread_id: str,
    ) -> ThreadDict | None:
        """Load a full conversation with messages as steps."""
        conv = self.store.load_conversation(thread_id)
        if conv is None:
            return None

        steps: list[StepDict] = []
        for i, msg in enumerate(conv.get("messages", [])):
            step_type = (
                "user_message"
                if msg["role"] == "human"
                else "assistant_message"
            )
            steps.append(
                StepDict(
                    id=f"{thread_id}_step_{i}",
                    threadId=thread_id,
                    parentId=None,
                    name=(
                        msg.get("agent_name")
                        or msg["role"]
                    ),
                    type=step_type,
                    output=msg["content"],
                    input="",
                    createdAt=msg.get("created_at", ""),
                    start=msg.get("created_at", ""),
                    end=msg.get("created_at", ""),
                    showInput=False,
                    metadata={},
                    tags=[],
                    isError=False,
                    command=None,
                    modes=None,
                    streaming=False,
                    waitForAnswer=False,
                    generation=None,
                    defaultOpen=None,
                    language=None,
                    feedback=None,
                ),
            )

        return ThreadDict(
            id=thread_id,
            createdAt=conv.get("created_at", ""),
            name=conv.get("title", "") or "Sans titre",
            userId="default",
            userIdentifier="default",
            tags=[],
            metadata=conv.get("metadata", {}),
            steps=steps,
            elements=[],
        )

    async def get_thread_author(
        self, thread_id: str,
    ) -> str:
        """Return the author identifier for a thread."""
        return "default"

    async def update_thread(
        self,
        thread_id: str,
        name: str | None = None,
        user_id: str | None = None,
        metadata: dict | None = None,
        tags: list[str] | None = None,
    ) -> None:
        """Update thread metadata (title)."""
        if name is not None:
            self.store.update_title(thread_id, name)
        logger.debug(
            "Thread {} updated (name={})", thread_id, name,
        )

    async def delete_thread(
        self, thread_id: str,
    ) -> bool:
        """Delete a conversation from the sidebar."""
        self.store.delete_conversation(thread_id)
        logger.info(
            "Thread {} deleted via sidebar", thread_id,
        )
        return True

    # ── Steps (messages) ─────────────────────────────────────────

    async def create_step(
        self, step_dict: StepDict,
    ) -> None:
        """Save a chat message/step to the database (no-op).
        
        We handle persistence manually in ``app.py`` so that we
        can gracefully capture completely streamed messages without
        needing to implement ``update_step``.
        """
        pass

    async def update_step(
        self, step_dict: StepDict,
    ) -> None:
        """Update a step (no-op for our store)."""

    async def delete_step(
        self, step_id: str,
    ) -> None:
        """Delete a step (no-op for our store)."""

    # ── Elements (attachments) ───────────────────────────────────

    async def create_element(
        self, element: Element,
    ) -> None:
        """Save an element (no-op for now)."""

    async def get_element(
        self,
        thread_id: str,
        element_id: str,
    ) -> ElementDict | None:
        """Retrieve an element (no-op)."""
        return None

    async def delete_element(
        self,
        element_id: str,
        thread_id: str | None = None,
    ) -> None:
        """Delete an element (no-op)."""

    # ── Feedback ─────────────────────────────────────────────────

    async def upsert_feedback(
        self, feedback: Feedback,
    ) -> str:
        """Save feedback (stub)."""
        return ""

    async def delete_feedback(
        self, feedback_id: str,
    ) -> bool:
        """Delete feedback (stub)."""
        return True

    # ── Favorites ────────────────────────────────────────────────

    async def get_favorite_steps(
        self, user_id: str,
    ) -> list[StepDict]:
        """Get favorite steps (stub)."""
        return []

    # ── Required BaseDataLayer abstracts ─────────────────────────

    def build_debug_url(self) -> str:
        """Return a debug URL (stub)."""
        return ""

    async def close(self) -> None:
        """Close connection pools (no-op for our simple SQLite store)."""
        pass
