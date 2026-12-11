"""Day 7 Persistent Debrief State Memory backed by SQLite + LangGraph Checkpointer.

Maintains:
1. LangGraph SqliteSaver checkpoints keyed by `thread_id` (survives process restarts
   and supports human-in-the-loop pause/resume at `hiring-manager-review`).
2. A lightweight `debrief_sessions` index table tracking candidate debrief status,
   recommended tier, disagreement count, and final hiring manager decision.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from greenhouse_debrief.config import get_settings


class DebriefMemoryStore:
    """Manages SQLite-backed LangGraph checkpoints and debrief session history."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.memory_db_path
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
        self.checkpointer.setup()
        self._init_index_table()

    def _init_index_table(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS debrief_sessions (
                thread_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                role_title TEXT NOT NULL,
                provider TEXT NOT NULL,
                status TEXT NOT NULL,
                recommended_tier TEXT,
                final_tier TEXT,
                disagreements_count INTEGER DEFAULT 0,
                redacted_signals_count INTEGER DEFAULT 0,
                offer_gate_cleared INTEGER DEFAULT 0,
                audit_summary TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def record_session(
        self,
        *,
        thread_id: str,
        candidate_id: str,
        candidate_name: str,
        role_title: str,
        provider: str,
        status: str,
        recommended_tier: str | None = None,
        final_tier: str | None = None,
        disagreements_count: int = 0,
        redacted_signals_count: int = 0,
        offer_gate_cleared: bool = False,
        audit_summary: dict[str, Any] | None = None,
    ) -> None:
        """Upsert debrief session summary in persistent SQLite memory."""
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO debrief_sessions (
                thread_id, candidate_id, candidate_name, role_title, provider,
                status, recommended_tier, final_tier, disagreements_count,
                redacted_signals_count, offer_gate_cleared, audit_summary, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                candidate_id=excluded.candidate_id,
                candidate_name=excluded.candidate_name,
                role_title=excluded.role_title,
                provider=excluded.provider,
                status=excluded.status,
                recommended_tier=excluded.recommended_tier,
                final_tier=excluded.final_tier,
                disagreements_count=excluded.disagreements_count,
                redacted_signals_count=excluded.redacted_signals_count,
                offer_gate_cleared=excluded.offer_gate_cleared,
                audit_summary=excluded.audit_summary,
                updated_at=excluded.updated_at
            """,
            (
                thread_id,
                candidate_id,
                candidate_name,
                role_title,
                provider,
                status,
                recommended_tier,
                final_tier,
                disagreements_count,
                redacted_signals_count,
                1 if offer_gate_cleared else 0,
                json.dumps(audit_summary or {}),
                now,
            ),
        )
        self.conn.commit()

    def list_sessions(self, candidate_id: str | None = None) -> list[dict[str, Any]]:
        """List stored debrief sessions ordered newest first."""
        cur = self.conn.cursor()
        if candidate_id:
            cur.execute(
                "SELECT * FROM debrief_sessions WHERE candidate_id = ? ORDER BY updated_at DESC",
                (candidate_id,),
            )
        else:
            cur.execute("SELECT * FROM debrief_sessions ORDER BY updated_at DESC")
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        for row in rows:
            row["offer_gate_cleared"] = bool(row["offer_gate_cleared"])
            try:
                row["audit_summary"] = json.loads(row.get("audit_summary") or "{}")
            except json.JSONDecodeError:
                row["audit_summary"] = {}
        return rows

    def delete_session(self, thread_id: str) -> None:
        """Delete session index and LangGraph checkpoint rows for a thread_id."""
        self.conn.execute("DELETE FROM debrief_sessions WHERE thread_id = ?", (thread_id,))
        self.conn.commit()
        self.checkpointer.delete_thread(thread_id)

    def close(self) -> None:
        self.conn.close()
