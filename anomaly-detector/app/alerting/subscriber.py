"""Async subscriber that drains the correlated alert queue and emails each one.

This is the last hop in the alert pipeline:

    detectors → correlator → out_queue → EmailSubscriber → EmailAlerter
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.alerting.email_alerting import EmailAlerter
    from app.detection.alert import Alert

_logger = logging.getLogger(__name__)

_BACKOFF_SEC: float = 1.0


class EmailSubscriber:
    """Background task pulling alerts from a queue and sending emails."""

    def __init__(
        self,
        *,
        alerter: EmailAlerter,
        in_queue: asyncio.Queue[Alert],
    ) -> None:
        """Wire the alerter + the queue produced by the correlator."""
        self._alerter = alerter
        self._in = in_queue
        self._stopped = asyncio.Event()

    async def stop(self) -> None:
        """Signal the run loop to exit."""
        self._stopped.set()

    async def run(self) -> None:
        """Drain ``in_queue`` and send emails until ``stop()`` is called."""
        _logger.info("email_subscriber_started")
        while not self._stopped.is_set():
            try:
                alert = await asyncio.wait_for(self._in.get(), timeout=1.0)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            try:
                result = await self._alerter.send(alert)
                _logger.info(
                    "email_subscriber_result",
                    extra={"alert_id": str(alert.id), "result": result.value},
                )
            except Exception:
                _logger.exception(
                    "email_subscriber_handle_failed",
                    extra={"alert_id": str(alert.id)},
                )
                await asyncio.sleep(_BACKOFF_SEC)
        _logger.info("email_subscriber_stopped")


__all__ = ["EmailSubscriber"]
