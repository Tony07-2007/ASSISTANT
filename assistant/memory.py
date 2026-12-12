"""SQLite-backed short-term and long-term memory for the assistant."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """Lightweight SQLite store for chat history, user facts, and pipeline schedules."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schedules (
                    id TEXT PRIMARY KEY,
                    pipeline_name TEXT NOT NULL,
                    trigger_type TEXT NOT NULL,
                    trigger_spec TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def add_message(self, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (role, content, created_at) VALUES (?, ?, ?)",
                (role, content, _utc_now()),
            )

    def get_recent_messages(self, limit: int = 20) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def clear_messages(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages")

    def set_fact(self, key: str, value: str) -> None:
        norm_key = key.strip().lower()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (norm_key, value.strip(), _utc_now()),
            )

    def get_fact(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM facts WHERE key = ?", (key.strip().lower(),)
            ).fetchone()
        return row["value"] if row else None

    def get_all_facts(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM facts ORDER BY key").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def delete_fact(self, key: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE key = ?", (key.strip().lower(),))
        return cur.rowcount > 0

    def save_schedule(
        self,
        schedule_id: str,
        pipeline_name: str,
        trigger_type: str,
        trigger_spec: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO schedules (id, pipeline_name, trigger_type, trigger_spec, params_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    pipeline_name = excluded.pipeline_name,
                    trigger_type = excluded.trigger_type,
                    trigger_spec = excluded.trigger_spec,
                    params_json = excluded.params_json
                """,
                (
                    schedule_id,
                    pipeline_name,
                    trigger_type,
                    trigger_spec,
                    json.dumps(params or {}),
                    _utc_now(),
                ),
            )

    def list_schedules(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, pipeline_name, trigger_type, trigger_spec, params_json, created_at FROM schedules ORDER BY created_at"
            ).fetchall()
        return [
            {
                "id": r["id"],
                "pipeline_name": r["pipeline_name"],
                "trigger_type": r["trigger_type"],
                "trigger_spec": r["trigger_spec"],
                "params": json.loads(r["params_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_schedule(self, schedule_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,))
        return cur.rowcount > 0
