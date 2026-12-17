from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Conversation:
    thread_id: str
    title: str
    updated_at: str


class ConversationStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def create(self, title: str = "New chat") -> str:
        thread_id = str(uuid.uuid4())
        now = datetime.now(UTC).isoformat()
        self._connection.execute(
            "INSERT INTO conversations (thread_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (thread_id, title, now, now),
        )
        self._connection.commit()
        return thread_id

    def ensure_conversation(self) -> str:
        row = self._connection.execute(
            "SELECT thread_id FROM conversations ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        return row[0] if row else self.create()

    def list_conversations(self) -> list[Conversation]:
        rows = self._connection.execute(
            "SELECT thread_id, title, updated_at FROM conversations "
            "ORDER BY updated_at DESC"
        ).fetchall()
        return [Conversation(*row) for row in rows]

    def update_title_if_new(self, thread_id: str, message: str) -> None:
        title = " ".join(message.split())[:48] or "New chat"
        now = datetime.now(UTC).isoformat()
        self._connection.execute(
            "UPDATE conversations SET title = ?, updated_at = ? "
            "WHERE thread_id = ? AND title = 'New chat'",
            (title, now, thread_id),
        )
        self._connection.commit()

    def touch(self, thread_id: str) -> None:
        self._connection.execute(
            "UPDATE conversations SET updated_at = ? WHERE thread_id = ?",
            (datetime.now(UTC).isoformat(), thread_id),
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()
