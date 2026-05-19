"""Nightly retention job.

Runs at ``settings.retention_schedule`` (default ``"0 3 * * *"``):

1. Migrate Redis hot-tier alerts older than
   ``retention_redis_hot_days`` (default 7) into the SQLite archive,
   then drop them from Redis.
2. Delete archived rows older than ``retention_sqlite_keep_days``
   (default 90) from the SQLite archive.
3. XTRIM the three ingest streams (``raw-logs``,
   ``stream:system-logs``, ``stream:funnel-events``) so only entries
   newer than ``retention_stream_keep_days`` (default 7) remain.
4. Trim the ``feedback_buffer`` ZSET to entries newer than
   ``retention_feedback_keep_days`` (default 30).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from app.detection.alert import Alert
from app.parser.log_router import FUNNEL_STREAM, RAW_STREAM, SYSTEM_STREAM

if TYPE_CHECKING:
    from app.config import Settings
    from app.scheduler.retrain_job import RetrainOrchestrator  # noqa: F401  (siblings ref)
    from app.storage.alert_store import AlertStore
    from app.storage.redis_client import RedisClient
    from app.storage.sqlite_archive import SqliteArchive

_logger = logging.getLogger(__name__)

# Stream names trimmed by the retention job.
_TRIMMED_STREAMS: tuple[str, ...] = (RAW_STREAM, SYSTEM_STREAM, FUNNEL_STREAM)
_ALERT_LIST_KEY: str = "alert_list"
_ALERT_KEY_PREFIX: str = "alerts:"
_FEEDBACK_BUFFER_KEY: str = "feedback_buffer"
_BATCH_SIZE: int = 500
_RUN_LOCK: asyncio.Lock = asyncio.Lock()


@dataclass(frozen=True, slots=True)
class RetentionOutcome:
    """Counters produced by one retention pass — handy for tests + logging."""

    started_at: datetime
    redis_archived: int
    sqlite_deleted: int
    stream_trimmed: dict[str, int]
    feedback_trimmed: int
    duration_sec: float


class RetentionJob:
    """One-shot retention sweep; constructible once + safe to invoke repeatedly."""

    def __init__(
        self,
        redis: RedisClient,
        store: AlertStore,
        archive: SqliteArchive,
        settings: Settings,
    ) -> None:
        """Hold references to the storage tiers + the typed Settings."""
        self._redis = redis
        self._store = store
        self._archive = archive
        self._settings = settings

    async def run(self, *, now: datetime | None = None) -> RetentionOutcome:
        """Execute all four retention sub-tasks. Serialised via module-level lock."""
        moment = now if now is not None else datetime.now(tz=UTC)
        async with _RUN_LOCK:
            return await self._run_locked(moment)

    async def _run_locked(self, moment: datetime) -> RetentionOutcome:
        start = time.monotonic()
        redis_archived = await self._migrate_redis_to_sqlite(moment)
        sqlite_deleted = await self._delete_old_sqlite_rows(moment)
        stream_trimmed = await self._trim_streams(moment)
        feedback_trimmed = await self._trim_feedback_buffer(moment)
        outcome = RetentionOutcome(
            started_at=moment,
            redis_archived=redis_archived,
            sqlite_deleted=sqlite_deleted,
            stream_trimmed=stream_trimmed,
            feedback_trimmed=feedback_trimmed,
            duration_sec=time.monotonic() - start,
        )
        _logger.info(
            "retention_done",
            extra={
                "redis_archived": redis_archived,
                "sqlite_deleted": sqlite_deleted,
                "stream_trimmed": stream_trimmed,
                "feedback_trimmed": feedback_trimmed,
                "duration_sec": outcome.duration_sec,
            },
        )
        return outcome

    # ── 1. Redis hot-tier → SQLite migration ─────────────────────────────

    async def _migrate_redis_to_sqlite(self, moment: datetime) -> int:
        cutoff = moment - timedelta(days=self._settings.retention_redis_hot_days)
        cutoff_score = cutoff.timestamp()
        moved = 0
        client = self._redis.client
        while True:
            # zrangebyscore returns members in score-ASC order; we cap each loop.
            members = await asyncio.wait_for(
                cast("Any", client.zrangebyscore)(
                    _ALERT_LIST_KEY,
                    min=0,
                    max=cutoff_score,
                    start=0,
                    num=_BATCH_SIZE,
                ),
                timeout=self._settings.redis_timeout_sec,
            )
            if not members:
                break
            batch: list[Alert] = []
            for member in members:
                sid = member.decode() if isinstance(member, bytes) else str(member)
                fields = await self._redis.hgetall(f"{_ALERT_KEY_PREFIX}{sid}")
                if not fields:
                    continue
                try:
                    batch.append(Alert.from_redis_fields(fields))
                except Exception:
                    _logger.exception(
                        "retention_skip_corrupt_alert",
                        extra={"alert_id": sid},
                    )
            if batch:
                inserted = await self._archive.insert_many(batch)
                moved += inserted
            # Remove from Redis regardless — they're now in SQLite (or were corrupt).
            removed = await self._redis.zremrangebyscore(
                _ALERT_LIST_KEY,
                0,
                cutoff_score,
            )
            if removed == 0:
                # Nothing more to migrate.
                break
            for member in members:
                sid = member.decode() if isinstance(member, bytes) else str(member)
                await self._redis.delete(f"{_ALERT_KEY_PREFIX}{sid}")
            if len(members) < _BATCH_SIZE:
                break
        return moved

    # ── 2. SQLite cold-tier eviction ─────────────────────────────────────

    async def _delete_old_sqlite_rows(self, moment: datetime) -> int:
        cutoff = moment - timedelta(days=self._settings.retention_sqlite_keep_days)
        return await self._archive.delete_older_than(cutoff.isoformat())

    # ── 3. Stream trim ───────────────────────────────────────────────────

    async def _trim_streams(self, moment: datetime) -> dict[str, int]:
        cutoff = moment - timedelta(days=self._settings.retention_stream_keep_days)
        min_id = f"{int(cutoff.timestamp() * 1000)}-0"
        result: dict[str, int] = {}
        for stream in _TRIMMED_STREAMS:
            try:
                before = await self._redis.xlen(stream)
                await asyncio.wait_for(
                    cast("Any", self._redis.client.xtrim)(stream, minid=min_id),
                    timeout=self._settings.redis_timeout_sec,
                )
                after = await self._redis.xlen(stream)
                result[stream] = max(0, before - after)
            except Exception:
                _logger.exception("retention_stream_trim_failed", extra={"stream": stream})
                result[stream] = 0
        return result

    # ── 4. feedback_buffer ZSET trim ─────────────────────────────────────

    async def _trim_feedback_buffer(self, moment: datetime) -> int:
        cutoff = moment - timedelta(days=self._settings.retention_feedback_keep_days)
        return await self._redis.zremrangebyscore(
            _FEEDBACK_BUFFER_KEY,
            0,
            cutoff.timestamp(),
        )


__all__ = ["RetentionJob", "RetentionOutcome"]
