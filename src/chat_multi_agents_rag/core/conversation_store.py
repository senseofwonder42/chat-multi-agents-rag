"""SQLite-based conversation persistence.

Stores conversations and their messages in an SQLite database so that
users can browse, load, and continue past conversations.

Usage::

    from chat_multi_agents_rag.core.conversation_store import (
        ConversationStore,
    )

    store = ConversationStore()         # uses settings.data_dir
    store.save_message(thread_id, "human", "Hello!", agent_name=None)
    store.save_message(thread_id, "ai", "Hi there!", agent_name="coder")
    convos = store.list_conversations()
"""

import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chat_multi_agents_rag.core.config import settings
from chat_multi_agents_rag.core.logging import logger


class ConversationStore:
    """Manage conversation persistence via SQLite.

    Attributes:
        db_path: Absolute path to the SQLite database file.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            data_dir = Path(settings.data_dir)
            data_dir.mkdir(parents=True, exist_ok=True)
            db_path = data_dir / "conversations.db"

        self.db_path = db_path
        self._init_db()

    # ── Schema ───────────────────────────────────────────────────────

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript(
                """\
                CREATE TABLE IF NOT EXISTS conversations (
                    thread_id   TEXT PRIMARY KEY,
                    title       TEXT NOT NULL DEFAULT '',
                    created_at  TEXT NOT NULL,
                    updated_at  TEXT NOT NULL,
                    metadata    TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id   TEXT NOT NULL,
                    role        TEXT NOT NULL,
                    content     TEXT NOT NULL DEFAULT '',
                    agent_name  TEXT,
                    created_at  TEXT NOT NULL,
                    FOREIGN KEY (thread_id)
                        REFERENCES conversations(thread_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_thread
                    ON messages(thread_id);
                """
            )
        logger.debug("Conversation DB initialised at {}", self.db_path)

    @contextlib.contextmanager
    def _connect(self):
        """Yield a new managed connection with WAL/FK support."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
        )
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.row_factory = sqlite3.Row
            with conn:  # Automatically commits on success, rolls back on error
                yield conn
        finally:
            conn.close()

    # ── Conversations CRUD ───────────────────────────────────────────

    def create_conversation(
        self,
        thread_id: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a new conversation entry.

        Args:
            thread_id: Unique identifier for the conversation.
            title: Short display title.
            metadata: Arbitrary metadata dict (serialised as JSON).
        """
        now = datetime.now(timezone.utc).isoformat()
        meta_json = json.dumps(metadata or {})
        with self._connect() as conn:
            conn.execute(
                """\
                INSERT OR IGNORE INTO conversations
                    (thread_id, title, created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, title, now, now, meta_json),
            )
        logger.debug(
            "Created conversation {} (title={})", thread_id, title,
        )

    def update_title(
        self, thread_id: str, title: str,
    ) -> None:
        """Update the title of an existing conversation."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE conversations SET title=?, updated_at=? "
                "WHERE thread_id=?",
                (title, now, thread_id),
            )

    def save_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        agent_name: str | None = None,
    ) -> None:
        """Append a message to an existing conversation.

        Args:
            thread_id: Conversation to append to.
            role: Message role (``human``, ``ai``, ``system``).
            content: Text content of the message.
            agent_name: Agent that produced the message, if any.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """\
                INSERT INTO messages
                    (thread_id, role, content, agent_name, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, role, content, agent_name, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at=? "
                "WHERE thread_id=?",
                (now, thread_id),
            )

    def load_conversation(
        self, thread_id: str,
    ) -> dict[str, Any] | None:
        """Load a conversation with all its messages.

        Args:
            thread_id: Conversation identifier.

        Returns:
            A dict with ``thread_id``, ``title``, ``created_at``,
            ``updated_at``, ``metadata``, and ``messages`` list,
            or ``None`` if not found.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return None

            messages = conn.execute(
                "SELECT role, content, agent_name, created_at "
                "FROM messages WHERE thread_id=? ORDER BY id",
                (thread_id,),
            ).fetchall()

        return {
            "thread_id": row["thread_id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "metadata": json.loads(row["metadata"]),
            "messages": [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "agent_name": m["agent_name"],
                    "created_at": m["created_at"],
                }
                for m in messages
            ],
        }

    def list_conversations(
        self, limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List conversations ordered by most recently updated.

        Args:
            limit: Maximum number of conversations to return.

        Returns:
            List of dicts with ``thread_id``, ``title``,
            ``updated_at``, and ``preview`` (first message excerpt).
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT thread_id, title, created_at, updated_at "
                "FROM conversations ORDER BY updated_at DESC "
                "LIMIT ?",
                (limit,),
            ).fetchall()

            result = []
            for row in rows:
                # Grab first human message as preview
                first_msg = conn.execute(
                    "SELECT content FROM messages "
                    "WHERE thread_id=? AND role='human' "
                    "ORDER BY id LIMIT 1",
                    (row["thread_id"],),
                ).fetchone()
                preview = ""
                if first_msg:
                    preview = first_msg["content"][:100]

                result.append(
                    {
                        "thread_id": row["thread_id"],
                        "title": row["title"] or preview[:40],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "preview": preview,
                    },
                )
            return result

    def delete_conversation(
        self, thread_id: str,
    ) -> None:
        """Delete a conversation and all its messages.

        Args:
            thread_id: Conversation to delete.
        """
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM conversations WHERE thread_id=?",
                (thread_id,),
            )
        logger.info("Deleted conversation {}", thread_id)
