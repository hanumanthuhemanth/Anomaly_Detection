"""Background log-anomaly consumer.

Subscribes to ``stream:system-logs`` (populated by the LogRouter), maintains
a per-service ``LogSequenceBuilder``, scores each new event when its window
is full, records the score against the dynamic threshold, and publishes an
``Alert`` to the in-process queue when the score crosses threshold.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

from anomaly_shared.parser.feature_engine import LogSequenceBuilder
from anomaly_shared.schemas.log_event import LogEvent

from app.detection.alert import Alert
from app.parser.log_router import SYSTEM_STREAM

if TYPE_CHECKING:
    from anomaly_shared.parser.vocab import Vocab

    from app.detection.threshold import DynamicThreshold
    from app.models.predictor import Predictor
    from app.storage.alert_store import AlertStore
    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

_BLOCK_MS: int = 500
_BATCH_COUNT: int = 100
_BACKOFF_SEC: float = 1.0
_MAX_SERVICE_BUILDERS: int = 1000


class _LRUBuilders(OrderedDict[str, LogSequenceBuilder]):
    """LRU cache of per-service LogSequenceBuilder; evicts oldest above cap."""

    def __init__(self, maxsize: int) -> None:
        super().__init__()
        self._max = maxsize

    def touch_or_create(
        self,
        service: str,
        factory: Callable[[], LogSequenceBuilder],
    ) -> LogSequenceBuilder:
        """Move ``service`` to the most-recently-used position (creating if absent)."""
        if service in self:
            self.move_to_end(service)
            return self[service]
        if len(self) >= self._max:
            evicted_key, _ = self.popitem(last=False)
            _logger.info("log_detector_lru_evict", extra={"service": evicted_key})
        builder = factory()
        self[service] = builder
        return builder


class LogDetector:
    """Async consumer that emits ``Alert`` objects on threshold breach."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        redis: RedisClient,
        predictor: Predictor,
        alert_store: AlertStore,
        threshold: DynamicThreshold,
        vocab: Vocab,
        alert_queue: asyncio.Queue[Alert],
        window_size: int = 20,
        start_id: str = "$",
    ) -> None:
        """Wire dependencies. Does not start the loop — call ``run()``."""
        self._redis = redis
        self._predictor = predictor
        self._alert_store = alert_store
        self._threshold = threshold
        self._vocab = vocab
        self._alert_queue = alert_queue
        self._window_size = window_size
        self._last_id = start_id
        self._stopped = asyncio.Event()
        self._builders = _LRUBuilders(maxsize=_MAX_SERVICE_BUILDERS)

    async def stop(self) -> None:
        """Signal the run loop to exit at the next iteration."""
        self._stopped.set()

    async def run(self) -> None:
        """Main consumer loop. Restarts on any exception after a short backoff."""
        _logger.info("log_detector_started", extra={"start_id": self._last_id})
        while not self._stopped.is_set():
            try:
                await self._iteration()
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger.exception("log_detector_iteration_failed")
                await asyncio.sleep(_BACKOFF_SEC)
        _logger.info("log_detector_stopped")

    async def _iteration(self) -> None:
        entries = await self._redis.xread(
            {SYSTEM_STREAM: self._last_id},
            count=_BATCH_COUNT,
            block_ms=_BLOCK_MS,
        )
        for stream_bytes, items in entries:
            if stream_bytes != SYSTEM_STREAM.encode():
                continue
            for entry_id, fields in items:
                await self._handle_event(entry_id.decode(), fields)
            if items:
                self._last_id = items[-1][0].decode()

    async def _handle_event(self, entry_id: str, fields: dict[bytes, bytes]) -> None:
        try:
            event = self._materialize_event(fields)
        except (ValueError, KeyError):
            _logger.warning("log_detector_unparseable_entry", extra={"entry_id": entry_id})
            return
        template_id = int(fields.get(b"template_id", b"0").decode() or 0)
        request_id = fields.get(b"request_id", b"").decode() or None

        builder = self._builders.touch_or_create(
            event.service,
            factory=lambda: LogSequenceBuilder(self._window_size, self._vocab),
        )
        builder.add(event, template_id=template_id)
        if not builder.ready():
            return

        tensor = builder.build()
        score = await self._predictor.score(tensor, fallback_metric=f"log:{event.service}")
        await self._threshold.record(score)

        if score < self._threshold.current():
            return

        # Build the alert — Alert.from_score returns None if below severity floor.
        alert = Alert.from_score(
            type="log",
            service=event.service,
            score=score,
            description=(
                f"Anomalous log pattern in {event.service}: score {score:.2f} "
                f"≥ threshold {self._threshold.current():.2f}"
            ),
            timestamp=event.timestamp,
            sample_logs=[event.message],
            model_version=self._predictor.version,
            request_ids=[request_id] if request_id else [],
        )
        if alert is None:
            return
        await self._alert_store.write(alert)
        with contextlib.suppress(asyncio.QueueFull):
            self._alert_queue.put_nowait(alert)
        _logger.info(
            "log_detector_alert",
            extra={
                "alert_id": str(alert.id),
                "service": event.service,
                "score": score,
                "severity": alert.severity,
            },
        )

    @staticmethod
    def _materialize_event(fields: dict[bytes, bytes]) -> LogEvent:
        """Rehydrate a LogEvent from the stream fields we publish in /ingest."""
        return LogEvent(
            timestamp=datetime.fromisoformat(fields[b"timestamp"].decode()),
            level=fields[b"level"].decode(),  # type: ignore[arg-type]
            service=fields[b"service"].decode(),
            message=fields[b"message"].decode(),
            user_id=(fields.get(b"user_id", b"").decode() or None),
            session_id=(fields.get(b"session_id", b"").decode() or None),
            event_name=(fields.get(b"event_name", b"").decode() or None),
        )


__all__ = ["LogDetector"]
