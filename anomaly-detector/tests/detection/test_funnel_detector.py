"""Tests for the FunnelDetector — drain, score, alert emission, threshold gate.

Covers T4.8: simulated funnel drop produces an alert; no-drop does not.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from app.detection.alert import Alert
from app.detection.funnel_detector import FunnelDetector
from app.detection.statistical_fallback import StatisticalFallback
from app.detection.threshold import DynamicThreshold
from app.models.predictor import Predictor
from app.models.versioning import ModelVersionStore
from app.parser.log_router import FUNNEL_STREAM
from app.storage.alert_store import AlertStore
from app.storage.baseline_redis import RedisBaselineStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


FUNNEL_EVENTS = ["page_view", "add_to_cart", "purchase"]


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def _publish_funnel(
    redis: RedisClient,
    *,
    event_name: str,
    timestamp: str = "2024-01-15T10:00:00+00:00",
) -> None:
    await redis.xadd(
        FUNNEL_STREAM,
        {
            "timestamp": timestamp,
            "level": "INFO",
            "service": "frontend",
            "message": f"funnel {event_name}",
            "user_id": "u1",
            "session_id": "",
            "event_name": event_name,
            "template_id": "0",
            "request_id": "req-1",
        },
    )


async def _run_for(detector: FunnelDetector, seconds: float) -> None:
    task = asyncio.create_task(detector.run())
    try:
        await asyncio.sleep(seconds)
    finally:
        await detector.stop()
        try:
            await asyncio.wait_for(task, timeout=3.0)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


@pytest.fixture
def predictor(tmp_path: Path) -> Predictor:
    store = ModelVersionStore(tmp_path / "models")
    return Predictor(store, StatisticalFallback(), device="cpu")


@pytest.fixture
def alert_store(fake_redis: FakeRedis, tmp_path: Path) -> AlertStore:
    """SqliteArchive auto-creates its schema on first call; no init needed."""
    archive = SqliteArchive(tmp_path / "alerts.db")
    return AlertStore(_wrap(fake_redis), archive)


# ─── happy path: drain pending + score current bucket ──────────────────────────


async def test_detector_emits_alert_when_score_exceeds_threshold(
    fake_redis: FakeRedis,
    predictor: Predictor,
    alert_store: AlertStore,
) -> None:
    redis = _wrap(fake_redis)
    baseline = RedisBaselineStore(redis)
    threshold = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.1)
    queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=100)

    detector = FunnelDetector(
        redis=redis,
        predictor=predictor,
        alert_store=alert_store,
        threshold=threshold,
        baseline=baseline,
        funnel_events=FUNNEL_EVENTS,
        alert_queue=queue,
        tick_seconds=1,
        start_id="0",
    )
    predictor.score = AsyncMock(return_value=0.95)  # type: ignore[method-assign]

    # Publish a few funnel events to populate the aggregator.
    for ev in ["page_view", "add_to_cart", "purchase", "page_view"]:
        await _publish_funnel(redis, event_name=ev)

    await _run_for(detector, 1.5)
    assert not queue.empty(), "expected funnel alert in queue"
    alert = queue.get_nowait()
    assert alert.type == "funnel"
    assert alert.funnel_breakdown is not None


async def test_detector_skips_when_score_below_threshold(
    fake_redis: FakeRedis,
    predictor: Predictor,
    alert_store: AlertStore,
) -> None:
    redis = _wrap(fake_redis)
    baseline = RedisBaselineStore(redis)
    threshold = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.9)
    queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=100)
    detector = FunnelDetector(
        redis=redis,
        predictor=predictor,
        alert_store=alert_store,
        threshold=threshold,
        baseline=baseline,
        funnel_events=FUNNEL_EVENTS,
        alert_queue=queue,
        tick_seconds=1,
        start_id="0",
    )
    predictor.score = AsyncMock(return_value=0.1)  # type: ignore[method-assign]

    for ev in ["page_view", "page_view", "purchase"]:
        await _publish_funnel(redis, event_name=ev)
    await _run_for(detector, 1.5)
    assert queue.empty(), "alert should NOT fire below threshold"


# ─── edge cases ────────────────────────────────────────────────────────────────


async def test_detector_skips_malformed_event(
    fake_redis: FakeRedis,
    predictor: Predictor,
    alert_store: AlertStore,
) -> None:
    redis = _wrap(fake_redis)
    baseline = RedisBaselineStore(redis)
    threshold = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.5)
    queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=100)
    detector = FunnelDetector(
        redis=redis,
        predictor=predictor,
        alert_store=alert_store,
        threshold=threshold,
        baseline=baseline,
        funnel_events=FUNNEL_EVENTS,
        alert_queue=queue,
        tick_seconds=1,
        start_id="0",
    )

    # Missing event_name → must be skipped, not crash.
    await redis.xadd(FUNNEL_STREAM, {"timestamp": "2024-01-15T10:00:00Z"})
    # Bad timestamp → also skipped.
    await redis.xadd(
        FUNNEL_STREAM,
        {"timestamp": "not-an-iso-string", "event_name": "page_view"},
    )
    await _run_for(detector, 1.2)
    # Survived without dying → no assertion needed beyond completing the run.


# ─── most-dropped-step helper ──────────────────────────────────────────────────


def test_most_dropped_step_returns_lowest_nonzero_event() -> None:
    bd = {"page_view": 100.0, "add_to_cart": 5.0, "purchase": 1.0, "conversion_rate": 0.01}
    assert FunnelDetector._most_dropped_step(bd) == "purchase"


def test_most_dropped_step_excludes_meta_keys() -> None:
    bd = {"conversion_rate": 0.0, "error_rate": 0.0}
    assert FunnelDetector._most_dropped_step(bd) is None


def test_most_dropped_step_ignores_zero_counts() -> None:
    bd = {"page_view": 0.0, "add_to_cart": 0.0, "purchase": 0.0}
    assert FunnelDetector._most_dropped_step(bd) is None


def test_most_dropped_step_with_single_nonzero_event() -> None:
    bd = {"page_view": 0.0, "add_to_cart": 7.0, "purchase": 0.0}
    assert FunnelDetector._most_dropped_step(bd) == "add_to_cart"
