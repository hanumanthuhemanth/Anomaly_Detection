"""Tests for the Redis-backed baseline store."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from app.storage.baseline_redis import RedisBaselineStore, baseline_key
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


# ─── Key format ──────────────────────────────────────────────────────────────


def test_baseline_key_format() -> None:
    assert baseline_key(0, 12, "purchase") == "baseline:0:12:purchase"


# ─── get / set ──────────────────────────────────────────────────────────────


async def test_get_missing_returns_zero(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    assert await store.get(0, 12, "purchase") == (0.0, 0.0)


async def test_set_and_get_roundtrip(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    await store.set_bucket(0, 12, "purchase", mean=10.5, std=2.25)
    assert await store.get(0, 12, "purchase") == (10.5, 2.25)


async def test_set_rejects_negative_values(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    with pytest.raises(ValueError, match="non-negative"):
        await store.set_bucket(0, 12, "purchase", mean=-1.0, std=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        await store.set_bucket(0, 12, "purchase", mean=0.0, std=-1.0)


async def test_get_with_corrupt_value_returns_zero(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    # Stuff a non-numeric value directly into Redis.
    await fake_redis.hset(
        baseline_key(0, 12, "purchase"),
        mapping={b"mean": b"not-a-number", b"std": b"5.0"},
    )
    assert await store.get(0, 12, "purchase") == (0.0, 0.0)


async def test_get_with_redis_error_returns_zero(fake_redis: FakeRedis) -> None:
    """Redis blowing up at runtime must not crash the caller."""
    store = RedisBaselineStore(_wrap(fake_redis))
    with patch.object(
        store._redis,
        "hgetall",
        new=AsyncMock(side_effect=RuntimeError("redis exploded")),
    ):
        assert await store.get(0, 12, "purchase") == (0.0, 0.0)


# ─── seed_from_dict ─────────────────────────────────────────────────────────


async def test_seed_empty_dict_is_noop(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    assert await store.seed_from_dict({}) == 0


async def test_seed_writes_all_buckets(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    seasonality = {
        (0, 12, "purchase"): (10.0, 1.0),
        (0, 13, "purchase"): (15.0, 2.0),
        (1, 12, "purchase"): (20.0, 3.0),
    }
    written = await store.seed_from_dict(seasonality)
    assert written == 3
    # Spot-check that each key is now readable.
    assert await store.get(0, 12, "purchase") == (10.0, 1.0)
    assert await store.get(0, 13, "purchase") == (15.0, 2.0)
    assert await store.get(1, 12, "purchase") == (20.0, 3.0)


async def test_seed_skips_negative_entries(fake_redis: FakeRedis) -> None:
    store = RedisBaselineStore(_wrap(fake_redis))
    seasonality: dict[tuple[int, int, str], tuple[float, float]] = {
        (0, 12, "purchase"): (10.0, 1.0),
        (0, 13, "purchase"): (-1.0, 1.0),  # bad
    }
    written = await store.seed_from_dict(seasonality)
    assert written == 1
    assert await store.get(0, 13, "purchase") == (0.0, 0.0)
