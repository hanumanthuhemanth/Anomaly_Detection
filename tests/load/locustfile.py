"""Locust scenario for the anomaly-detector ingest pipeline.

Targets 1000 logs/min per simulated source, p95 < 100ms end-to-end at
``POST /ingest``. Each task posts a batch of 10 log events so a single
user generates ~16-20 requests/min producing ~160-200 logs/min;
``-u 5 -r 5`` matches the 1000 logs/min/IP target with one IP.

Usage:

    locust -f tests/load/locustfile.py \\
        --host https://YOUR_HOST \\
        --headless -u 5 -r 5 -t 30m \\
        --csv=tests/load/results

Requirements: the ``API_KEY`` environment variable must match the
detector's configured key, otherwise every request is rejected with 401
before the upstream measurement is meaningful.
"""

from __future__ import annotations

import os
import random
import uuid
from datetime import UTC, datetime
from typing import ClassVar

from locust import HttpUser, between, events, task

BATCH_SIZE: int = 10
SERVICES: tuple[str, ...] = (
    "payment-service",
    "auth-service",
    "checkout",
    "search",
    "billing",
)
LEVELS: tuple[str, ...] = ("INFO", "INFO", "INFO", "INFO", "WARN", "ERROR")  # weighted
EVENT_NAMES: tuple[str, ...] = (
    "page_view",
    "add_to_cart",
    "purchase",
    "login",
    "feature_used",
    "",  # most events have no funnel name
    "",
    "",
)


def _log_event() -> dict[str, str]:
    now_iso = datetime.now(tz=UTC).isoformat()
    return {
        "timestamp": now_iso,
        "level": random.choice(LEVELS),  # noqa: S311  (non-crypto)
        "service": random.choice(SERVICES),  # noqa: S311
        "message": f"req {uuid.uuid4().hex[:8]} ok",
        "event_name": random.choice(EVENT_NAMES),  # noqa: S311
        "user_id": f"u-{random.randint(0, 999)}",  # noqa: S311
        "session_id": uuid.uuid4().hex[:16],
    }


@events.test_start.add_listener
def _check_env(**_kwargs: object) -> None:
    if "API_KEY" not in os.environ:
        msg = "API_KEY env var is required so requests are authenticated"
        raise RuntimeError(msg)


class IngestUser(HttpUser):
    """Hammers ``POST /ingest`` with batched log events at ~1000 logs/min/user."""

    wait_time = between(0.4, 0.6)  # ~600ms ⇒ ~100 batches/min ⇒ 1000 logs/min
    headers: ClassVar[dict[str, str]] = {}

    def on_start(self) -> None:
        """Stamp the API key on the per-user header set."""
        self.headers = {
            "Authorization": f"Bearer {os.environ['API_KEY']}",
            "Content-Type": "application/json",
        }

    @task(10)
    def ingest_batch(self) -> None:
        """Send a batch of BATCH_SIZE log events to /ingest."""
        payload = [_log_event() for _ in range(BATCH_SIZE)]
        with self.client.post(
            "/ingest",
            headers=self.headers,
            json=payload,
            name="POST /ingest",
            catch_response=True,
        ) as resp:
            if resp.status_code == 202:  # noqa: PLR2004  (HTTP code)
                resp.success()
            elif resp.status_code == 429:  # noqa: PLR2004
                resp.success()  # nginx rate limit is allowed under load
            else:
                resp.failure(f"unexpected status {resp.status_code}: {resp.text[:200]}")

    @task(1)
    def health_check(self) -> None:
        """Background health probe — should never 5xx."""
        with self.client.get(
            "/health",
            name="GET /health",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:  # noqa: PLR2004
                resp.success()
            else:
                resp.failure(f"health returned {resp.status_code}")


__all__ = ["BATCH_SIZE", "IngestUser"]
