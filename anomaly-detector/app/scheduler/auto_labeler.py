"""Weak-supervision auto-labeler.

For every alert in the lookback window that has neither a human ``label``
nor an ``auto_label``, we count ERROR-level logs in the 30 minutes
following the alert. If that count exceeds
``settings.auto_label_error_threshold`` the alert is marked
``auto_label='real'``; otherwise it is marked ``auto_label='false'``.

Human labels (set via the dashboard) ALWAYS take precedence — the
auto-labeler only sets ``auto_label`` and never touches ``label``.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

from app.detection.alert import AutoLabel
from app.parser.log_router import SYSTEM_STREAM

if TYPE_CHECKING:
    from app.config import Settings
    from app.detection.alert import Alert
    from app.storage.alert_store import AlertStore
    from app.storage.redis_client import RedisClient
    from app.storage.sqlite_archive import SqliteArchive

_logger = logging.getLogger(__name__)

_ARCHIVE_PAGE_SIZE: int = 10_000
_HOT_TIER_PAGE_SIZE: int = 1_000
_STREAM_PAGE_SIZE: int = 10_000
_ERROR_LEVEL: bytes = b"ERROR"


def _stream_id(ms: int, seq: int = 0) -> str:
    return f"{ms}-{seq}"


class AutoLabeler:
    """Assigns ``auto_label`` to unlabeled alerts by counting post-event errors."""

    def __init__(
        self,
        redis: RedisClient,
        store: AlertStore,
        archive: SqliteArchive,
        settings: Settings,
    ) -> None:
        """Wire the storage tiers + system-logs stream the labeler reads from."""
        self._redis = redis
        self._store = store
        self._archive = archive
        self._settings = settings

    async def label_unlabeled(self, now: datetime | None = None) -> int:
        """Label every eligible alert; returns the number of new labels written."""
        moment = now if now is not None else datetime.now(tz=UTC)
        cutoff = moment - timedelta(days=self._settings.threshold_tuner_lookback_days)
        candidates = await self._eligible_alerts(cutoff)

        written = 0
        for alert in candidates:
            try:
                count = await self._count_post_alert_errors(alert)
            except Exception:
                _logger.exception(
                    "auto_labeler_count_failed",
                    extra={"alert_id": str(alert.id)},
                )
                continue
            auto_label: AutoLabel = (
                "real" if count > self._settings.auto_label_error_threshold else "false"
            )
            if await self._store.update_auto_label(alert.id, auto_label):
                written += 1
                _logger.info(
                    "auto_labeler_assigned",
                    extra={
                        "alert_id": str(alert.id),
                        "auto_label": auto_label,
                        "error_count": count,
                    },
                )
        _logger.info(
            "auto_labeler_finished",
            extra={"candidates": len(candidates), "labeled": written},
        )
        return written

    async def _eligible_alerts(self, cutoff: datetime) -> list[Alert]:
        cutoff_iso = cutoff.isoformat()
        cold_items, _ = await self._archive.query(
            date_from=cutoff_iso,
            limit=_ARCHIVE_PAGE_SIZE,
        )
        hot_items = await self._store.read_recent(limit=_HOT_TIER_PAGE_SIZE)
        seen: set[UUID] = set()
        out: list[Alert] = []
        for source in (hot_items, cold_items):
            for alert in source:
                if alert.id in seen:
                    continue
                if alert.timestamp < cutoff:
                    continue
                if alert.label is not None:
                    continue
                if alert.auto_label is not None:
                    continue
                seen.add(alert.id)
                out.append(alert)
        return out

    async def _count_post_alert_errors(self, alert: Alert) -> int:
        start_ms = int(alert.timestamp.timestamp() * 1000)
        end_ms = start_ms + self._settings.auto_label_window_sec * 1000
        entries = await self._redis.xrange(
            SYSTEM_STREAM,
            min_id=_stream_id(start_ms),
            max_id=_stream_id(end_ms),
            count=_STREAM_PAGE_SIZE,
        )
        return sum(1 for _, fields in entries if fields.get(b"level") == _ERROR_LEVEL)


__all__ = ["AutoLabeler"]
