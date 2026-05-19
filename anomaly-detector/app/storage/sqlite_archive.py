"""SQLite cold-tier archive for alerts older than 7 days.

The Redis hot tier (HSET ``alerts:{id}``) holds recent alerts for fast dashboard
reads. A nightly job (T8.5) migrates older entries here; the dashboard
transparently merges both tiers when listing.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import aiosqlite
import orjson

from app.detection.alert import Alert, AlertSeverity, AlertType

if TYPE_CHECKING:
    from pathlib import Path

_logger = logging.getLogger(__name__)

_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    service TEXT NOT NULL,
    score REAL NOT NULL,
    severity TEXT NOT NULL,
    description TEXT NOT NULL,
    affected_users INTEGER,
    sample_logs TEXT,
    funnel_breakdown TEXT,
    label TEXT,
    auto_label TEXT,
    created_at TEXT NOT NULL,
    model_version TEXT,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_service ON alerts(service);
CREATE INDEX IF NOT EXISTS idx_alerts_label ON alerts(label);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
"""


class SqliteArchive:
    """Cold-tier alert archive."""

    def __init__(self, path: Path) -> None:
        """Wrap a SQLite file path; tables are lazily created on first use."""
        self._path = path
        self._initialized = False

    async def _ensure_schema(self) -> None:
        if self._initialized:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._path) as db:
            await db.executescript(_SCHEMA)
            await db.commit()
        self._initialized = True

    async def insert(self, alert: Alert) -> None:
        """Upsert ``alert`` into the archive (idempotent on id)."""
        await self._ensure_schema()
        async with aiosqlite.connect(self._path) as db:
            await db.execute(
                """INSERT OR REPLACE INTO alerts
                (id, timestamp, type, service, score, severity, description,
                 affected_users, sample_logs, funnel_breakdown, label,
                 auto_label, created_at, model_version, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                alert.to_sqlite_row(),
            )
            await db.commit()

    async def insert_many(self, alerts: list[Alert]) -> int:
        """Bulk upsert via executemany. Returns count inserted."""
        if not alerts:
            return 0
        await self._ensure_schema()
        rows = [a.to_sqlite_row() for a in alerts]
        async with aiosqlite.connect(self._path) as db:
            await db.executemany(
                """INSERT OR REPLACE INTO alerts
                (id, timestamp, type, service, score, severity, description,
                 affected_users, sample_logs, funnel_breakdown, label,
                 auto_label, created_at, model_version, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            await db.commit()
        return len(rows)

    async def get(self, alert_id: str) -> Alert | None:
        """Read a single alert by id (UUID string), or None when absent."""
        await self._ensure_schema()
        async with aiosqlite.connect(self._path) as db:
            cursor = await db.execute(
                "SELECT payload_json FROM alerts WHERE id = ? LIMIT 1",
                (alert_id,),
            )
            row = await cursor.fetchone()
            await cursor.close()
        if row is None:
            return None
        return Alert.model_validate(orjson.loads(row[0]))

    async def query(  # noqa: PLR0913
        self,
        *,
        service: str | None = None,
        severity: AlertSeverity | None = None,
        alert_type: AlertType | None = None,
        label: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Alert], int]:
        """Query archived alerts with filters. Returns (items, total_matching)."""
        await self._ensure_schema()
        clauses: list[str] = []
        params: list[object] = []
        if service:
            clauses.append("service = ?")
            params.append(service)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if alert_type:
            clauses.append("type = ?")
            params.append(alert_type)
        if label:
            clauses.append("label = ?")
            params.append(label)
        if date_from:
            clauses.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("timestamp <= ?")
            params.append(date_to)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

        async with aiosqlite.connect(self._path) as db:
            # ``where`` is built from a fixed allowlist of column clauses above
            # — all user values are bound parameters, never interpolated.
            count_cur = await db.execute(
                f"SELECT COUNT(*) FROM alerts{where}",  # noqa: S608
                params,
            )
            count_row = await count_cur.fetchone()
            await count_cur.close()
            total = int(count_row[0]) if count_row else 0

            data_cur = await db.execute(
                f"SELECT payload_json FROM alerts{where} "  # noqa: S608
                "ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            )
            data_rows = await data_cur.fetchall()
            await data_cur.close()

        items = [Alert.model_validate(orjson.loads(r[0])) for r in data_rows]
        return items, total

    async def update_label(self, alert_id: str, label: str) -> bool:
        """Update the label for an archived alert (both the column and payload_json)."""
        return await self._update_field(alert_id, "label", label)

    async def update_auto_label(self, alert_id: str, auto_label: str) -> bool:
        """Update the auto_label for an archived alert (column + payload_json)."""
        return await self._update_field(alert_id, "auto_label", auto_label)

    async def _update_field(self, alert_id: str, field: str, value: str) -> bool:
        if field not in {"label", "auto_label"}:
            msg = f"refusing to mutate unsupported column {field!r}"
            raise ValueError(msg)
        await self._ensure_schema()
        async with aiosqlite.connect(self._path) as db:
            # Read the current payload, mutate the field, write back so the
            # canonical Alert.from_redis_fields / model_validate stays in sync.
            cur = await db.execute(
                "SELECT payload_json FROM alerts WHERE id = ?",
                (alert_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return False
            payload = orjson.loads(row[0])
            payload[field] = value
            cur2 = await db.execute(
                f"UPDATE alerts SET {field} = ?, payload_json = ? WHERE id = ?",  # noqa: S608
                (value, orjson.dumps(payload).decode(), alert_id),
            )
            await db.commit()
            updated = (cur2.rowcount or 0) > 0
            await cur2.close()
        return bool(updated)

    async def delete_older_than(self, cutoff_iso: str) -> int:
        """Remove rows with ``timestamp < cutoff_iso``. Returns count removed."""
        await self._ensure_schema()
        async with aiosqlite.connect(self._path) as db:
            cur = await db.execute(
                "DELETE FROM alerts WHERE timestamp < ?",
                (cutoff_iso,),
            )
            await db.commit()
            removed = int(cur.rowcount or 0)
            await cur.close()
        return removed


__all__ = ["SqliteArchive"]
