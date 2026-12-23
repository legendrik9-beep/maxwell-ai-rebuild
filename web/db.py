"""SQLite persistence for maxwell-llm web chats."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = os.environ.get("MXW_DB_PATH", "web/data/chat.db")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def make_auto_title(prompt: str, max_len: int = 50) -> str:
    """Create a concise chat title from the first user prompt without an LLM call."""
    cleaned = re.sub(r"\s+", " ", (prompt or "").strip())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    clipped = cleaned[:max_len].rstrip()
    if " " in clipped and len(clipped) > 20:
        clipped = clipped.rsplit(" ", 1)[0].rstrip(" ,.;:-")
    return f"{clipped}…"


def _connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Initialize SQLite schema if not present."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                thinking TEXT NOT NULL DEFAULT '',
                tool_events_json TEXT NOT NULL DEFAULT '[]',
                sources_json TEXT NOT NULL DEFAULT '[]',
                stats_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_chat_id_id
                ON messages(chat_id, id);
            """
        )


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "chat_id": row["chat_id"],
        "role": row["role"],
        "content": row["content"],
        "thinking": row["thinking"] or "",
        "tool_events": _safe_json_loads(row["tool_events_json"], []),
        "sources": _safe_json_loads(row["sources_json"], []),
        "stats": _safe_json_loads(row["stats_json"], {}),
        "created_at": row["created_at"],
    }


def list_chats(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all chats ordered newest-updated first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM chats c
            LEFT JOIN messages m ON m.chat_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.created_at DESC
            """
        ).fetchall()
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "message_count": r["message_count"],
        }
        for r in rows
    ]


def create_chat(title: str = "New Chat", db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Create a new chat and return its representation."""
    chat_id = uuid.uuid4().hex[:16]
    now = _utc_now_iso()
    clean_title = (title or "New Chat").strip() or "New Chat"
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (chat_id, clean_title, now, now),
        )
    return {
        "id": chat_id,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def get_chat(chat_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Load a chat including all messages ordered chronologically."""
    with _connect(db_path) as conn:
        chat_row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
        if chat_row is None:
            return None
        msg_rows = conn.execute(
            """
            SELECT id, chat_id, role, content, thinking,
                   tool_events_json, sources_json, stats_json, created_at
            FROM messages
            WHERE chat_id = ?
            ORDER BY id ASC
            """,
            (chat_id,),
        ).fetchall()
    return {
        "id": chat_row["id"],
        "title": chat_row["title"],
        "created_at": chat_row["created_at"],
        "updated_at": chat_row["updated_at"],
        "messages": [_row_to_message(r) for r in msg_rows],
    }


def rename_chat(chat_id: str, title: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Rename an existing chat."""
    clean_title = re.sub(r"\s+", " ", (title or "").strip())
    if not clean_title:
        return None
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
            (clean_title, now, chat_id),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
    return {
        "id": row["id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def delete_chat(chat_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> bool:
    """Delete a chat and cascade-delete its messages."""
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return cur.rowcount > 0


def save_exchange(
    chat_id: str,
    user_content: str,
    assistant_content: str,
    *,
    thinking: str = "",
    tool_events: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    stats: dict[str, Any] | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Atomically store a user + assistant message pair and auto-title on first prompt."""
    now_user = _utc_now_iso()
    now_asst = _utc_now_iso()
    tool_events_json = json.dumps(tool_events or [], ensure_ascii=False)
    sources_json = json.dumps(sources or [], ensure_ascii=False)
    stats_json = json.dumps(stats or {}, ensure_ascii=False)

    with _connect(db_path) as conn:
        chat_row = conn.execute(
            "SELECT title FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
        if chat_row is None:
            raise KeyError(f"Chat not found: {chat_id}")

        existing_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()["cnt"]

        cur_u = conn.execute(
            """
            INSERT INTO messages (chat_id, role, content, thinking, tool_events_json, sources_json, stats_json, created_at)
            VALUES (?, 'user', ?, '', '[]', '[]', '{}', ?)
            """,
            (chat_id, user_content, now_user),
        )
        user_msg_id = cur_u.lastrowid

        cur_a = conn.execute(
            """
            INSERT INTO messages (chat_id, role, content, thinking, tool_events_json, sources_json, stats_json, created_at)
            VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?)
            """,
            (chat_id, assistant_content, thinking or "", tool_events_json, sources_json, stats_json, now_asst),
        )
        assistant_msg_id = cur_a.lastrowid

        title = chat_row["title"]
        if existing_count == 0 and (not title or title.strip().lower() in {"new chat", "neuer chat"}):
            title = make_auto_title(user_content)
            conn.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (title, now_asst, chat_id),
            )
        else:
            conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (now_asst, chat_id),
            )

    return {
        "user_message_id": user_msg_id,
        "assistant_message_id": assistant_msg_id,
        "title": title,
    }


def get_history_for_model(chat_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, str]]:
    """Return user/assistant message history formatted for mxw_chat --stdio-json reset."""
    chat = get_chat(chat_id, db_path=db_path)
    if chat is None:
        return []
    history: list[dict[str, str]] = []
    for msg in chat["messages"]:
        if msg["role"] in ("user", "assistant"):
            history.append({"role": msg["role"], "content": msg["content"]})
    return history
