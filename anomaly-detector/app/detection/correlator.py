"""Cross-signal correlator.

Subscribes to the in-process alert queue and emits a synthetic ``correlated``
alert when a log alert and a funnel alert fire within a configurable window
(default 2 minutes). The synthetic alert references both sources via
``request_ids`` and bumps confidence slightly to flag higher certainty.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from typing import TYPE_CHECKING

from app.detection.alert import Alert

if TYPE_CHECKING:
    from app.storage.alert_store import AlertStore

_logger = logging.getLogger(__name__)

CORRELATION_WINDOW_SEC: int = 120
CONFIDENCE_BUMP: float = 0.05
_BACKOFF_SEC: float = 1.0


class Correlator:
    """Async task that watches the in-process alert queue for correlations."""

    def __init__(
        self,
        *,
        alert_store: AlertStore,
        in_queue: asyncio.Queue[Alert],
        out_queue: asyncio.Queue[Alert],
        window_sec: int = CORRELATION_WINDOW_SEC,
    ) -> None:
        """Wire dependencies. Does not start the loop — call ``run()``."""
        self._alert_store = alert_store
        self._in = in_queue
        self._out = out_queue
        self._window_sec = window_sec
        self._stopped = asyncio.Event()
        # Per-service rolling histories, indexed by type ("log" / "funnel").
        self._recent: dict[str, dict[str, deque[Alert]]] = {"log": {}, "funnel": {}}

    async def stop(self) -> None:
        """Signal the run loop to exit."""
        self._stopped.set()

    async def run(self) -> None:
        """Drain ``in_queue`` and emit correlated alerts into ``out_queue``."""
        _logger.info("correlator_started")
        while not self._stopped.is_set():
            try:
                alert = await asyncio.wait_for(self._in.get(), timeout=1.0)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            try:
                await self._handle(alert)
            except Exception:
                _logger.exception("correlator_handle_failed", extra={"alert_id": str(alert.id)})
                await asyncio.sleep(_BACKOFF_SEC)
        _logger.info("correlator_stopped")

    async def _handle(self, alert: Alert) -> None:
        # We only correlate base detectors; ignore already-correlated alerts.
        if alert.type == "correlated":
            with contextlib.suppress(asyncio.QueueFull):
                self._out.put_nowait(alert)
            return

        self._record(alert)
        partner = self._find_partner(alert)
        if partner is None:
            with contextlib.suppress(asyncio.QueueFull):
                self._out.put_nowait(alert)
            return

        merged = await self._make_correlated(alert, partner)
        if merged is None:
            with contextlib.suppress(asyncio.QueueFull):
                self._out.put_nowait(alert)
            return

        await self._alert_store.write(merged)
        with contextlib.suppress(asyncio.QueueFull):
            self._out.put_nowait(merged)
        _logger.info(
            "correlator_emitted",
            extra={
                "alert_id": str(merged.id),
                "service": merged.service,
                "from_log": str(partner.id if partner.type == "log" else alert.id),
                "from_funnel": str(partner.id if partner.type == "funnel" else alert.id),
            },
        )

    def _record(self, alert: Alert) -> None:
        """Append ``alert`` to its (type, service) history and prune stale entries."""
        bucket = self._recent.setdefault(alert.type, {}).setdefault(alert.service, deque())
        bucket.append(alert)
        self._prune(bucket, anchor=alert)

    def _prune(self, bucket: deque[Alert], anchor: Alert) -> None:
        cutoff = anchor.timestamp.timestamp() - self._window_sec
        while bucket and bucket[0].timestamp.timestamp() < cutoff:
            bucket.popleft()

    def _find_partner(self, alert: Alert) -> Alert | None:
        """Look for an alert of the *other* type within the window for this service."""
        other_type = "funnel" if alert.type == "log" else "log"
        candidates = self._recent.get(other_type, {}).get(alert.service)
        if not candidates:
            # Funnel detector emits with service='funnel'; correlate against any log alert.
            if other_type == "log" and alert.service == "funnel":
                for log_bucket in self._recent.get("log", {}).values():
                    self._prune(log_bucket, anchor=alert)
                    if log_bucket:
                        return log_bucket[-1]
            return None
        self._prune(candidates, anchor=alert)
        return candidates[-1] if candidates else None

    async def _make_correlated(self, a: Alert, b: Alert) -> Alert | None:
        """Build a single correlated alert from a (log, funnel) pair (in any order)."""
        log_alert, funnel_alert = (a, b) if a.type == "log" else (b, a)
        merged_score = min(1.0, max(log_alert.score, funnel_alert.score) + CONFIDENCE_BUMP)
        return Alert.from_score(
            type="correlated",
            service=log_alert.service,
            score=merged_score,
            description=(
                f"{log_alert.service} log anomaly correlates with funnel drop — "
                f"likely root cause is {log_alert.service}"
            ),
            timestamp=max(log_alert.timestamp, funnel_alert.timestamp),
            sample_logs=log_alert.sample_logs[:3],
            funnel_breakdown=funnel_alert.funnel_breakdown,
            model_version=log_alert.model_version or funnel_alert.model_version,
            request_ids=[
                *(log_alert.request_ids or []),
                *(funnel_alert.request_ids or []),
            ],
        )


__all__ = ["CONFIDENCE_BUMP", "CORRELATION_WINDOW_SEC", "Correlator"]
