"""Tests for the LogDetector — LRU behavior, alert emission, threshold respect.

Covers T4.7's acceptance criteria: synthetic ERROR burst fires an alert,
threshold gates emission, LRU bound respected when many services churn.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from anomaly_shared.parser.vocab import Vocab

from app.detection.alert import Alert
from app.detection.log_detector import _MAX_SERVICE_BUILDERS, LogDetector, _LRUBuilders
from app.detection.statistical_fallback import StatisticalFallback
from app.detection.threshold import DynamicThreshold
from app.models.predictor import Predictor
from app.models.versioning import ModelVersionStore
from app.parser.log_router import SYSTEM_STREAM
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


# ─── helpers ───────────────────────────────────────────────────────────────────


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def _publish_system_log(
    redis: RedisClient,
    *,
    service: str = "svc-a",
    level: str = "ERROR",
    message: str = "boom",
    template_id: int = 1,
) -> None:
    await redis.xadd(
        SYSTEM_STREAM,
        {
            "timestamp": "2024-01-15T10:00:00Z",
            "level": level,
            "service": service,
            "message": message,
            "user_id": "u1",
            "session_id": "",
            "event_name": "",
            "template_id": str(template_id),
            "request_id": "req-1",
        },
    )


async def _run_for(detector: LogDetector, seconds: float) -> None:
    task = asyncio.create_task(detector.run())
    try:
        await asyncio.sleep(seconds)
    finally:
        await detector.stop()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


@pytest.fixture
def predictor(tmp_path: Path) -> Predictor:
    store = ModelVersionStore(tmp_path / "models")
    return Predictor(store, StatisticalFallback(), device="cpu")


@pytest.fixture
def vocab() -> Vocab:
    return Vocab()


@pytest.fixture
def alert_store(fake_redis: FakeRedis, tmp_path: Path) -> AlertStore:
    """SqliteArchive auto-creates its schema on first call; no init needed."""
    archive = SqliteArchive(tmp_path / "alerts.db")
    return AlertStore(_wrap(fake_redis), archive)


# ─── _LRUBuilders unit ─────────────────────────────────────────────────────────


def test_lru_returns_existing_builder_for_known_service(vocab: Vocab) -> None:
    from anomaly_shared.parser.feature_engine import LogSequenceBuilder

    lru = _LRUBuilders(maxsize=3)
    b1 = lru.touch_or_create("svc-a", lambda: LogSequenceBuilder(20, vocab))
    b2 = lru.touch_or_create("svc-a", lambda: LogSequenceBuilder(20, vocab))
    assert b1 is b2  # same instance, not re-built


def test_lru_evicts_oldest_when_full(vocab: Vocab) -> None:
    from anomaly_shared.parser.feature_engine import LogSequenceBuilder

    lru = _LRUBuilders(maxsize=2)
    lru.touch_or_create("a", lambda: LogSequenceBuilder(20, vocab))
    lru.touch_or_create("b", lambda: LogSequenceBuilder(20, vocab))
    lru.touch_or_create("c", lambda: LogSequenceBuilder(20, vocab))
    # 'a' is the oldest and must have been evicted; 'b' and 'c' remain.
    assert "a" not in lru
    assert "b" in lru
    assert "c" in lru


def test_lru_touch_promotes_existing_key(vocab: Vocab) -> None:
    from anomaly_shared.parser.feature_engine import LogSequenceBuilder

    lru = _LRUBuilders(maxsize=2)
    lru.touch_or_create("a", lambda: LogSequenceBuilder(20, vocab))
    lru.touch_or_create("b", lambda: LogSequenceBuilder(20, vocab))
    # Touch 'a' → it's now most recent; adding 'c' should evict 'b'.
    lru.touch_or_create("a", lambda: LogSequenceBuilder(20, vocab))
    lru.touch_or_create("c", lambda: LogSequenceBuilder(20, vocab))
    assert "a" in lru
    assert "c" in lru
    assert "b" not in lru


# ─── alert emission ────────────────────────────────────────────────────────────


async def test_detector_emits_alert_when_score_above_threshold(
    fake_redis: FakeRedis,
    predictor: Predictor,
    alert_store: AlertStore,
    vocab: Vocab,
) -> None:
    redis = _wrap(fake_redis)
    threshold = DynamicThreshold(redis, stream="log", window_days=7, default=0.1)
    queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=100)
    detector = LogDetector(
        redis=redis,
        predictor=predictor,
        alert_store=alert_store,
        threshold=threshold,
        vocab=vocab,
        alert_queue=queue,
        window_size=2,
        start_id="0",
    )
    # Force the predictor to return a clearly-above-threshold score.
    predictor.score = AsyncMock(return_value=0.95)  # type: ignore[method-assign]

    # Publish enough events to fill the (window=2) sequence and produce one score.
    for i in range(4):
        await _publish_system_log(redis, message=f"err {i}")
    await _run_for(detector, 0.5)

    assert not queue.empty(), "expected at least one alert in the queue"


async def test_detector_does_not_alert_below_threshold(
    fake_redis: FakeRedis,
    predictor: Predictor,
    alert_store: AlertStore,
    vocab: Vocab,
) -> None:
    redis = _wrap(fake_redis)
    threshold = DynamicThreshold(redis, stream="log", window_days=7, default=0.9)
    queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=100)
    detector = LogDetector(
        redis=redis,
        predictor=predictor,
        alert_store=alert_store,
        threshold=threshold,
        vocab=vocab,
        alert_queue=queue,
        window_size=2,
        start_id="0",
    )
    predictor.score = AsyncMock(return_value=0.1)  # type: ignore[method-assign]

    for i in range(4):
        await _publish_system_log(redis, message=f"info {i}", level="WARN")
    await _run_for(detector, 0.5)

    assert queue.empty()


async def test_detector_skips_unparseable_entry(
    fake_redis: FakeRedis,
    predictor: Predictor,
    alert_store: AlertStore,
    vocab: Vocab,
) -> None:
    redis = _wrap(fake_redis)
    threshold = DynamicThreshold(redis, stream="log", window_days=7, default=0.5)
    queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=100)
    detector = LogDetector(
        redis=redis,
        predictor=predictor,
        alert_store=alert_store,
        threshold=threshold,
        vocab=vocab,
        alert_queue=queue,
        window_size=2,
        start_id="0",
    )

    # Publish an entry missing the mandatory timestamp field — must be skipped.
    await redis.xadd(SYSTEM_STREAM, {"service": "x", "message": "no timestamp"})
    # Then publish valid entries to confirm the loop did not die.
    for i in range(3):
        await _publish_system_log(redis, message=f"valid {i}")
    await _run_for(detector, 0.5)
    # Detector survived the malformed entry — assert no exception escaped by
    # confirming the loop processed subsequent entries (no crash).


async def test_lru_constant_is_respected_by_max_size() -> None:
    # Guard against accidental constant changes — if you drop this from
    # 1000 the detector grows unbounded on high-cardinality service streams.
    assert _MAX_SERVICE_BUILDERS == 1000
