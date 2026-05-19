"""Recompute the global anomaly threshold from labeled alert scores.

For each retrain cycle we look at the last
``threshold_tuner_lookback_days`` worth of human-labeled alerts and set
the threshold to the midpoint between the mean 'real' score and the
mean 'false' score. When either class has fewer than
``threshold_tuner_min_per_label`` samples we keep the current threshold
unchanged.

The tuned value is persisted to Redis under
``THRESHOLD_TUNER_KEY`` so it survives detector restarts and so the
orchestrator can read it back when assembling the retrain log entry.
"""

from __future__ import annotations

import logging
import statistics
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from app.config import Settings
    from app.detection.alert import Alert
    from app.storage.alert_store import AlertStore
    from app.storage.redis_client import RedisClient
    from app.storage.sqlite_archive import SqliteArchive

_logger = logging.getLogger(__name__)

THRESHOLD_TUNER_KEY: str = "retrain:tuned_threshold"
_HOT_TIER_PAGE_SIZE: int = 1_000
_COLD_TIER_PAGE_SIZE: int = 10_000


class ThresholdTuner:
    """Compute + persist the global anomaly threshold from labeled feedback."""

    def __init__(
        self,
        redis: RedisClient,
        store: AlertStore,
        archive: SqliteArchive,
        settings: Settings,
    ) -> None:
        """Wire up the resources used to read labels + write the tuned value."""
        self._redis = redis
        self._store = store
        self._archive = archive
        self._settings = settings
        self._current = settings.anomaly_threshold

    @property
    def current(self) -> float:
        """Return the most recently committed threshold."""
        return self._current

    async def load_persisted(self) -> float | None:
        """Read ``THRESHOLD_TUNER_KEY`` from Redis if it has ever been written."""
        raw = await self._redis.get(THRESHOLD_TUNER_KEY)
        if raw is None:
            return None
        try:
            value = float(raw.decode() if isinstance(raw, bytes) else str(raw))
        except ValueError:
            _logger.warning(
                "threshold_tuner_persisted_unparseable",
                extra={"raw": repr(raw)},
            )
            return None
        self._current = value
        return value

    async def tune(self, now: datetime | None = None) -> float:
        """Recompute the threshold; returns the new (or unchanged) value."""
        moment = now if now is not None else datetime.now(tz=UTC)
        cutoff = moment - timedelta(days=self._settings.threshold_tuner_lookback_days)

        real_scores, false_scores = await self._collect_labeled_scores(cutoff)
        min_per_label = self._settings.threshold_tuner_min_per_label

        if len(real_scores) < min_per_label or len(false_scores) < min_per_label:
            _logger.info(
                "threshold_tuner_insufficient",
                extra={
                    "real": len(real_scores),
                    "false": len(false_scores),
                    "min_per_label": min_per_label,
                    "current": self._current,
                },
            )
            return self._current

        raw_value = (statistics.fmean(real_scores) + statistics.fmean(false_scores)) / 2
        new_value = max(
            self._settings.threshold_tuner_min,
            min(self._settings.threshold_tuner_max, raw_value),
        )
        await self._redis.set(THRESHOLD_TUNER_KEY, f"{new_value:.6f}")
        _logger.info(
            "threshold_tuner_committed",
            extra={
                "real": len(real_scores),
                "false": len(false_scores),
                "raw": raw_value,
                "clamped": new_value,
                "previous": self._current,
            },
        )
        self._current = new_value
        return new_value

    async def _collect_labeled_scores(
        self,
        cutoff: datetime,
    ) -> tuple[list[float], list[float]]:
        cutoff_iso = cutoff.isoformat()
        cold_real, _ = await self._archive.query(
            label="real",
            date_from=cutoff_iso,
            limit=_COLD_TIER_PAGE_SIZE,
        )
        cold_false, _ = await self._archive.query(
            label="false",
            date_from=cutoff_iso,
            limit=_COLD_TIER_PAGE_SIZE,
        )
        hot_recent = await self._store.read_recent(limit=_HOT_TIER_PAGE_SIZE)

        seen: set[UUID] = set()
        real: list[float] = []
        false: list[float] = []

        def _emit(alert: Alert) -> None:
            if alert.id in seen:
                return
            if alert.timestamp < cutoff:
                return
            seen.add(alert.id)
            if alert.label == "real":
                real.append(alert.score)
            elif alert.label == "false":
                false.append(alert.score)

        for alert in hot_recent:
            _emit(alert)
        for alert in cold_real:
            _emit(alert)
        for alert in cold_false:
            _emit(alert)

        return real, false


__all__ = ["THRESHOLD_TUNER_KEY", "ThresholdTuner"]
