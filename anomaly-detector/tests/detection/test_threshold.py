"""Tests for DynamicThreshold."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from app.detection.threshold import MIN_SAMPLES, DynamicThreshold
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def test_current_returns_default_initially(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, default=0.85)
    assert t.current() == 0.85


async def test_refresh_uses_default_when_under_min_samples(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, default=0.85)
    # Record a few scores (below MIN_SAMPLES).
    for _ in range(MIN_SAMPLES - 1):
        await t.record(0.3)
    new = await t.refresh()
    assert new == pytest.approx(0.85)


async def test_refresh_computes_mean_plus_alpha_std(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, alpha_std=3.0, default=0.85)
    # Inject many scores ourselves to exercise the math.
    scores = [0.1, 0.15, 0.12, 0.18, 0.2, 0.22, 0.14, 0.16, 0.19, 0.13] * 5  # 50 samples
    for s in scores:
        await t.record(s)
    new = await t.refresh()
    arr = np.asarray(scores)
    expected = float(arr.mean() + 3 * arr.std(ddof=1))
    expected = max(0.5, min(0.99, expected))
    assert new == pytest.approx(expected, rel=1e-3)


async def test_refresh_clamps_to_upper_bound(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, alpha_std=10.0, default=0.85)
    # Scores with huge spread → unclamped result would exceed 0.99.
    for s in [0.1, 0.9] * 25:  # 50 samples
        await t.record(s)
    new = await t.refresh()
    assert new <= 0.99


async def test_refresh_clamps_to_lower_bound(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, default=0.85)
    # Lots of identical low scores → mean + 0*std might fall below 0.5.
    for _ in range(50):
        await t.record(0.1)
    new = await t.refresh()
    assert new >= 0.5


async def test_record_ignores_out_of_range_scores(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, default=0.85)
    await t.record(-0.1)
    await t.record(1.5)
    members = await fake_redis.zrange(f"scores:log", 0, -1)  # noqa: F541
    assert members == []


async def test_refresh_prunes_old_scores(fake_redis: FakeRedis) -> None:
    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=1, default=0.85)
    # Insert two scores: one fresh, one ~10 days old.
    fresh_ts = time.time()
    old_ts = fresh_ts - 10 * 86400
    await fake_redis.zadd("scores:log", {f"{fresh_ts}:0.5": fresh_ts})
    await fake_redis.zadd("scores:log", {f"{old_ts}:0.99": old_ts})
    await t.refresh()
    remaining = await fake_redis.zrange("scores:log", 0, -1)
    assert all(b"0.99" not in m for m in remaining)


async def test_refresh_tolerates_redis_error(fake_redis: FakeRedis) -> None:
    """Redis blowing up mid-refresh leaves the cached threshold untouched."""
    from unittest.mock import AsyncMock, patch

    t = DynamicThreshold(_wrap(fake_redis), "log", window_days=7, default=0.85)
    with patch.object(t._redis, "zremrangebyscore", new=AsyncMock(side_effect=RuntimeError)):
        new = await t.refresh()
    assert new == 0.85
