"""Tests for AlertCooldown."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

from app.alerting.dedup import AlertCooldown
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def test_first_call_allows_send(fake_redis: FakeRedis) -> None:
    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=60)
    assert await cooldown.should_send("payment-service") is True


async def test_immediate_second_call_blocked(fake_redis: FakeRedis) -> None:
    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=60)
    await cooldown.should_send("payment-service")
    assert await cooldown.should_send("payment-service") is False


async def test_different_services_dont_share_cooldown(fake_redis: FakeRedis) -> None:
    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=60)
    assert await cooldown.should_send("a") is True
    assert await cooldown.should_send("b") is True


async def test_disabled_cooldown_always_allows(fake_redis: FakeRedis) -> None:
    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=0)
    assert await cooldown.should_send("a") is True
    assert await cooldown.should_send("a") is True


async def test_fail_open_on_redis_error(fake_redis: FakeRedis) -> None:
    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=60)
    with patch.object(cooldown._redis, "set", new=AsyncMock(side_effect=RuntimeError("redis"))):
        # On Redis error, we must NOT silently drop a critical alert.
        assert await cooldown.should_send("payment-service") is True
