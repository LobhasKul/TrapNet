"""SQLite-backed investigation case persistence for TrapNet."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CaseStore:
    """Stores and retrieves Screenshot-to-Graph investigation cases in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    screenshots_count INTEGER NOT NULL,
                    accounts_extracted INTEGER NOT NULL,
                    suspicious_comments INTEGER NOT NULL,
                    flagged_accounts INTEGER NOT NULL,
                    clusters_found INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_case(self, title: str, payload: dict[str, Any]) -> dict[str, Any]:
        case_id = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        summary = payload.get("summary", {})
        screenshots_count = len(payload.get("screenshots", []))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, title, created_at, screenshots_count,
                    accounts_extracted, suspicious_comments, flagged_accounts,
                    clusters_found, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    title.strip() or f"Investigation {case_id}",
                    now,
                    screenshots_count,
                    int(summary.get("accounts_extracted", 0)),
                    int(summary.get("suspicious_comments", 0)),
                    int(summary.get("flagged_accounts", 0)),
                    int(summary.get("clusters_found", 0)),
                    json.dumps(payload),
                ),
            )
            conn.commit()
        return {
            "case_id": case_id,
            "title": title.strip() or f"Investigation {case_id}",
            "created_at": now,
            "screenshots_count": screenshots_count,
            "summary": summary,
        }

    def list_cases(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT case_id, title, created_at, screenshots_count,
                       accounts_extracted, suspicious_comments, flagged_accounts, clusters_found
                FROM cases
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT case_id, title, created_at, payload_json FROM cases WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        if not row:
            return None
        payload = json.loads(row["payload_json"])
        return {
            "case_id": row["case_id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "analysis": payload,
        }

    def delete_case(self, case_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM cases WHERE case_id = ?", (case_id,))
            conn.commit()
            return cur.rowcount > 0
