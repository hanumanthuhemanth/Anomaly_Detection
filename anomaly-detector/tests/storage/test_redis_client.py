"""Tests for the async Redis client wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


# ─── Helper ──────────────────────────────────────────────────────────────────


def _wrap_with_fake(fake: FakeRedis) -> RedisClient:
    """Construct a RedisClient whose .client is a pre-built fakeredis instance."""
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


# ─── connect/ping/close ──────────────────────────────────────────────────────


async def test_connect_and_ping(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.ping() is True
    await client.close()
    assert await client.ping() is False


async def test_ping_returns_false_before_connect() -> None:
    client = RedisClient("redis://localhost:6379")
    assert await client.ping() is False
    await client.close()


async def test_client_property_raises_before_connect() -> None:
    client = RedisClient("redis://localhost:6379")
    with pytest.raises(RuntimeError, match="connect"):
        _ = client.client
    await client.close()


# ─── xadd / xlen / xread ─────────────────────────────────────────────────────


async def test_xadd_and_xlen(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    for i in range(5):
        await client.xadd("test-stream", {"i": i, "msg": f"event-{i}"})
    assert await client.xlen("test-stream") == 5


async def test_xread_returns_entries(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    await client.xadd("test-stream", {"a": "1"})
    await client.xadd("test-stream", {"a": "2"})
    result = await client.xread({"test-stream": "0"}, count=10, block_ms=100)
    assert result
    stream_name, entries = result[0]
    assert stream_name == b"test-stream"
    assert len(entries) == 2


async def test_xread_returns_empty_on_no_new_entries(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    await client.xadd("test-stream", {"a": "1"})
    # Reading from $ (latest) with a short block should give empty.
    result = await client.xread({"test-stream": "$"}, count=10, block_ms=10)
    assert result == []


# ─── string ops ──────────────────────────────────────────────────────────────


async def test_set_get_delete(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.set("k", "v") is True
    assert await client.get("k") == b"v"
    assert await client.delete("k") == 1
    assert await client.get("k") is None


async def test_set_nx_idempotent(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.set("k", "first", nx=True) is True
    # Second NX must not overwrite and must return False.
    assert await client.set("k", "second", nx=True) is False
    assert await client.get("k") == b"first"


async def test_expire(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    await client.set("k", "v")
    assert await client.expire("k", 60) is True
    # Non-existent key returns False.
    assert await client.expire("absent", 60) is False


async def test_delete_with_no_keys_is_zero(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.delete() == 0


# ─── hash ops ────────────────────────────────────────────────────────────────


async def test_hset_hget_hgetall(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.hset("h", {"a": "1", "b": "2"}) == 2
    assert await client.hget("h", "a") == b"1"
    assert await client.hget("h", "missing") is None
    full = await client.hgetall("h")
    assert full == {b"a": b"1", b"b": b"2"}


async def test_hset_empty_mapping_is_noop(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.hset("h", {}) == 0


# ─── sorted set ops ──────────────────────────────────────────────────────────


async def test_zadd_zrange_zremrangebyscore(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    await client.zadd("z", {"a": 1.0, "b": 2.0, "c": 3.0})
    items = await client.zrange("z", 0, -1)
    assert items == [b"a", b"b", b"c"]
    items_desc = await client.zrange("z", 0, -1, desc=True)
    assert items_desc == [b"c", b"b", b"a"]
    removed = await client.zremrangebyscore("z", 2.0, 3.0)
    assert removed == 2
    remaining = await client.zrange("z", 0, -1)
    assert remaining == [b"a"]


async def test_zadd_empty_mapping(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    assert await client.zadd("z", {}) == 0


# ─── pipeline ────────────────────────────────────────────────────────────────


async def test_pipeline_batches_operations(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    async with client.pipeline() as pipe:
        for i in range(50):
            pipe.xadd("bulk-stream", {"i": i})
    assert await client.xlen("bulk-stream") == 50


# ─── error / timeout paths ───────────────────────────────────────────────────


async def test_ping_returns_false_on_timeout(fake_redis: FakeRedis) -> None:
    client = _wrap_with_fake(fake_redis)
    with patch.object(client._client, "ping", new=AsyncMock(side_effect=TimeoutError)):
        assert await client.ping() is False


async def test_ping_returns_false_on_redis_error(fake_redis: FakeRedis) -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    client = _wrap_with_fake(fake_redis)
    with patch.object(
        client._client,
        "ping",
        new=AsyncMock(side_effect=RedisConnectionError("boom")),
    ):
        assert await client.ping() is False
