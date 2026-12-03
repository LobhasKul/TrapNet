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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS investigation_events (
                    event_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    target TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    accounts_scanned INTEGER NOT NULL,
                    flagged_accounts INTEGER NOT NULL,
                    comments_scanned INTEGER NOT NULL,
                    suspicious_comments INTEGER NOT NULL,
                    clusters_found INTEGER NOT NULL,
                    human_verified INTEGER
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

    def log_investigation(
        self,
        *,
        kind: str,
        target: str,
        verdict: str,
        risk_score: float,
        accounts_scanned: int = 0,
        flagged_accounts: int = 0,
        comments_scanned: int = 0,
        suspicious_comments: int = 0,
        clusters_found: int = 0,
    ) -> str:
        """Record a live investigation event (screenshot, profile, or email) in SQLite."""
        event_id = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO investigation_events (
                    event_id, created_at, kind, target, verdict, risk_score,
                    accounts_scanned, flagged_accounts, comments_scanned,
                    suspicious_comments, clusters_found, human_verified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    event_id,
                    now,
                    kind,
                    target[:160] or kind,
                    verdict,
                    round(float(risk_score), 4),
                    int(accounts_scanned),
                    int(flagged_accounts),
                    int(comments_scanned),
                    int(suspicious_comments),
                    int(clusters_found),
                ),
            )
            conn.commit()
        return event_id

    def set_event_feedback(self, event_id: str, is_correct: bool) -> bool:
        """Store human analyst verification (accurate=1, false_alarm=0) for live field accuracy."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE investigation_events SET human_verified = ? WHERE event_id = ?",
                (1 if is_correct else 0, event_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def clear_investigations(self) -> None:
        """Clear all logged live investigation events."""
        with self._connect() as conn:
            conn.execute("DELETE FROM investigation_events")
            conn.commit()

    def get_live_summary(self, limit: int = 15) -> dict[str, Any]:
        """Compute live metrics across all investigated screenshots, profiles, and emails."""
        with self._connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM investigation_events ORDER BY rowid DESC"
                ).fetchall()
            ]

        total = len(rows)
        verdict_counts = {"SAFE": 0, "CAUTION": 0, "UNSAFE": 0, "UNVERIFIED": 0}
        by_kind = {
            "screenshot": {"tool": "Screenshots", "SAFE": 0, "CAUTION": 0, "UNSAFE": 0, "total": 0},
            "profile":    {"tool": "Profiles",    "SAFE": 0, "CAUTION": 0, "UNSAFE": 0, "total": 0},
            "email":      {"tool": "Emails",      "SAFE": 0, "CAUTION": 0, "UNSAFE": 0, "total": 0},
        }
        totals = {
            "accounts_scanned": 0,
            "flagged_accounts": 0,
            "comments_scanned": 0,
            "suspicious_comments": 0,
            "clusters_found": 0,
        }
        risk_sum = 0.0
        verified_rows = []
        for r in rows:
            v = str(r.get("verdict") or "UNVERIFIED").upper()
            verdict_counts[v if v in verdict_counts else "UNVERIFIED"] += 1
            k = str(r.get("kind") or "screenshot")
            if k in by_kind:
                by_kind[k]["total"] += 1
                if v in ("SAFE", "CAUTION", "UNSAFE"):
                    by_kind[k][v] += 1
            for tk in totals:
                totals[tk] += int(r.get(tk) or 0)
            risk_sum += float(r.get("risk_score") or 0.0)
            if r.get("human_verified") is not None:
                verified_rows.append(int(r["human_verified"]))

        v_total = len(verified_rows)
        v_correct = sum(verified_rows)
        return {
            "total_scans": total,
            "screenshot_scans": by_kind["screenshot"]["total"],
            "profile_scans": by_kind["profile"]["total"],
            "email_scans": by_kind["email"]["total"],
            "verdict_counts": verdict_counts,
            "totals": totals,
            "mean_risk_score": round(risk_sum / total, 4) if total > 0 else 0.0,
            "verified_feedback_count": v_total,
            "verified_correct_count": v_correct,
            "live_human_accuracy": round(v_correct / v_total, 4) if v_total > 0 else None,
            "by_tool": list(by_kind.values()),
            "recent_events": rows[:limit],
        }
