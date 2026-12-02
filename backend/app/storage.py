"""SQLite persistence layer for user progress, mastery, notes, bookmarks, and experiments."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone

DB_PATH = os.environ.get(
    "LSTM_LAB_DB_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "lstm_lab.db"),
)


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_state (
            user_id TEXT PRIMARY KEY,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def load_user_state(user_id: str) -> dict | None:
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT state_json, updated_at FROM user_state WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if not row:
            return None
        return {"state": json.loads(row[0]), "updatedAt": row[1]}
    finally:
        conn.close()


def save_user_state(user_id: str, state: dict) -> str:
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn()
    try:
        conn.execute(
            """
            INSERT INTO user_state (user_id, state_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
              state_json = excluded.state_json,
              updated_at = excluded.updated_at
            """,
            (user_id, json.dumps(state), now),
        )
        conn.commit()
        return now
    finally:
        conn.close()
