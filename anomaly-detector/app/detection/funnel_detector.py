"""Periodic funnel-anomaly consumer.

Reads new funnel-events from Redis on a fixed-tick cadence, accumulates them
into ``FunnelBucketAggregator``, runs the current minute's vector through the
predictor, and emits an ``Alert`` (with funnel_breakdown) on threshold breach.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from anomaly_shared.parser.feature_engine import FunnelBucketAggregator

from app.detection.alert import Alert
from app.parser.log_router import FUNNEL_STREAM

if TYPE_CHECKING:
    from app.detection.threshold import DynamicThreshold
    from app.models.predictor import Predictor
    from app.storage.alert_store import AlertStore
    from app.storage.baseline_redis import RedisBaselineStore
    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

_BACKOFF_SEC: float = 5.0
_BATCH_COUNT: int = 500


class FunnelDetector:
    """Background task scoring funnel traffic on a configurable tick."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        redis: RedisClient,
        predictor: Predictor,
        alert_store: AlertStore,
        threshold: DynamicThreshold,
        baseline: RedisBaselineStore,
        funnel_events: list[str],
        alert_queue: asyncio.Queue[Alert],
        tick_seconds: int = 60,
        start_id: str = "$",
    ) -> None:
        """Wire dependencies. Does not start the loop — call ``run()``."""
        self._redis = redis
        self._predictor = predictor
        self._alert_store = alert_store
        self._threshold = threshold
        self._aggregator = FunnelBucketAggregator(funnel_events, baseline)
        self._alert_queue = alert_queue
        self._tick = max(1, tick_seconds)
        self._last_id = start_id
        self._stopped = asyncio.Event()

    async def stop(self) -> None:
        """Signal the run loop to exit at the next iteration."""
        self._stopped.set()

    async def run(self) -> None:
        """Main loop: drain pending funnel events, then score the current minute."""
        _logger.info("funnel_detector_started")
        while not self._stopped.is_set():
            try:
                await self._drain_pending()
                await self._score_current_bucket()
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger.exception("funnel_detector_iteration_failed")
                await asyncio.sleep(_BACKOFF_SEC)
                continue
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), timeout=self._tick)
        _logger.info("funnel_detector_stopped")

    async def _drain_pending(self) -> None:
        """Consume all new funnel-stream entries and add them to the aggregator."""
        entries = await self._redis.xread(
            {FUNNEL_STREAM: self._last_id},
            count=_BATCH_COUNT,
            block_ms=0,
        )
        for stream_bytes, items in entries:
            if stream_bytes != FUNNEL_STREAM.encode():
                continue
            for _entry_id, fields in items:
                event_name = fields.get(b"event_name", b"").decode()
                ts_raw = fields.get(b"timestamp", b"").decode()
                if not event_name or not ts_raw:
                    continue
                try:
                    ts = datetime.fromisoformat(ts_raw)
                except ValueError:
                    continue
                await self._aggregator.add_event(ts, event_name)
            if items:
                self._last_id = items[-1][0].decode()

    async def _score_current_bucket(self) -> None:
        now = datetime.now(tz=UTC)
        vector, breakdown = await self._aggregator.build(now)
        # Predictor expects [B, T, D]; for funnel we wrap into a 1-step "sequence".
        tensor = vector.unsqueeze(0).unsqueeze(0)
        score = await self._predictor.score(tensor, fallback_metric="funnel:global")
        await self._threshold.record(score)

        if score < self._threshold.current():
            return

        # Identify the dominant dropped step for a more informative description.
        dropped = self._most_dropped_step(breakdown)
        alert = Alert.from_score(
            type="funnel",
            service="funnel",
            score=score,
            description=(
                f"Funnel anomaly: score {score:.2f} ≥ threshold "
                f"{self._threshold.current():.2f}"
                + (f" — biggest drop: {dropped}" if dropped else "")
            ),
            timestamp=now,
            funnel_breakdown={k: float(v) for k, v in breakdown.items()},
            model_version=self._predictor.version,
        )
        if alert is None:
            return
        await self._alert_store.write(alert)
        with contextlib.suppress(asyncio.QueueFull):
            self._alert_queue.put_nowait(alert)
        _logger.info(
            "funnel_detector_alert",
            extra={"alert_id": str(alert.id), "score": score, "severity": alert.severity},
        )

    @staticmethod
    def _most_dropped_step(breakdown: dict[str, float]) -> str | None:
        """Return the funnel step with the most negative deviation from baseline."""
        # We only have raw counts in ``breakdown`` here; a richer indicator would
        # require the trainer's seasonality. As a placeholder, pick the lowest
        # non-zero count step (excluding the meta-keys).
        candidates = {
            k: v
            for k, v in breakdown.items()
            if k not in {"conversion_rate", "error_rate"} and v > 0
        }
        if not candidates:
            return None
        return min(candidates.items(), key=lambda kv: kv[1])[0]


__all__ = ["FunnelDetector"]
