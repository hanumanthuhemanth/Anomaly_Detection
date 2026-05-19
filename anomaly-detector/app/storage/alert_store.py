"""Two-tier alert storage: Redis hot path + SQLite cold archive.

* Writes always go to Redis first; the archive is populated by a nightly
  retention job (T8.5).
* Reads check Redis first and fall through to SQLite if not present, so
  the dashboard sees a single unified view of all alerts.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.detection.alert import Alert, AlertLabel, AutoLabel
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from uuid import UUID

    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

_ALERT_KEY_PREFIX: str = "alerts:"
_ALERT_LIST_KEY: str = "alert_list"
_LAST_ALERT_TS_KEY: str = "last_alert_ts"


def _alert_key(alert_id: str) -> str:
    return f"{_ALERT_KEY_PREFIX}{alert_id}"


class AlertStore:
    """Read/write alerts across the Redis hot tier and SQLite cold archive."""

    def __init__(self, redis: RedisClient, archive: SqliteArchive) -> None:
        """Wrap the shared Redis client + a SQLite archive instance."""
        self._redis = redis
        self._archive = archive

    # ── Write path ───────────────────────────────────────────────────────

    async def write(self, alert: Alert) -> None:
        """Persist an alert to Redis. Adds to the sorted set indexed by timestamp."""
        score = alert.timestamp.timestamp()
        key = _alert_key(str(alert.id))
        async with self._redis.pipeline() as pipe:
            pipe.hset(key, mapping=alert.to_redis_fields())
            pipe.expire(key, 60 * 60 * 24 * 30)  # 30-day Redis TTL safety net
            pipe.zadd(_ALERT_LIST_KEY, {str(alert.id): score})
            pipe.set(_LAST_ALERT_TS_KEY, alert.timestamp.isoformat())
        _logger.info(
            "alert_store_write",
            extra={"alert_id": str(alert.id), "service": alert.service, "severity": alert.severity},
        )

    # ── Read path ────────────────────────────────────────────────────────

    async def read(self, alert_id: UUID | str) -> Alert | None:
        """Try Redis first; fall through to the SQLite archive if not found."""
        sid = str(alert_id)
        fields = await self._redis.hgetall(_alert_key(sid))
        if fields:
            try:
                return Alert.from_redis_fields(fields)
            except Exception:
                _logger.exception("alert_store_redis_deserialize_failed", extra={"alert_id": sid})
        return await self._archive.get(sid)

    async def update_label(self, alert_id: UUID | str, label: AlertLabel) -> bool:
        """Idempotent label update. Tries Redis first, archive second."""
        sid = str(alert_id)
        key = _alert_key(sid)
        existing = await self._redis.hgetall(key)
        if existing:
            existing_label = existing.get(b"label", b"").decode()
            if existing_label == label:
                return False  # idempotent: nothing changed
            await self._redis.hset(key, {b"label": label.encode()})
            return True
        return await self._archive.update_label(sid, label)

    async def update_auto_label(self, alert_id: UUID | str, auto_label: AutoLabel) -> bool:
        """Idempotent auto-label update. Tries Redis first, archive second."""
        sid = str(alert_id)
        key = _alert_key(sid)
        existing = await self._redis.hgetall(key)
        if existing:
            existing_value = existing.get(b"auto_label", b"").decode()
            if existing_value == auto_label:
                return False
            await self._redis.hset(key, {b"auto_label": auto_label.encode()})
            return True
        return await self._archive.update_auto_label(sid, auto_label)

    async def last_alert_ts(self) -> str | None:
        """Return the ISO timestamp of the most recent alert ever written, or None."""
        raw = await self._redis.get(_LAST_ALERT_TS_KEY)
        if raw is None:
            return None
        return raw.decode() if isinstance(raw, bytes) else str(raw)

    # ── Listing (merged tier reads) ─────────────────────────────────────

    async def list_recent_ids(self, limit: int = 50, offset: int = 0) -> list[str]:
        """Return the ``limit`` most-recent alert ids from the Redis hot tier."""
        end = offset + limit - 1
        # zrange with desc=True returns newest-first.
        raw = await self._redis.zrange(_ALERT_LIST_KEY, offset, end, desc=True)
        return [r.decode() if isinstance(r, bytes) else str(r) for r in raw]

    async def read_recent(self, limit: int = 50, offset: int = 0) -> list[Alert]:
        """Hydrate a page of recent alerts from Redis (skipping any deserialize failures)."""
        ids = await self.list_recent_ids(limit=limit, offset=offset)
        if not ids:
            return []
        out: list[Alert] = []
        for sid in ids:
            fields = await self._redis.hgetall(_alert_key(sid))
            if not fields:
                continue
            try:
                out.append(Alert.from_redis_fields(fields))
            except Exception:
                _logger.exception("alert_store_skip_corrupt", extra={"alert_id": sid})
        return out


__all__ = ["AlertStore"]
