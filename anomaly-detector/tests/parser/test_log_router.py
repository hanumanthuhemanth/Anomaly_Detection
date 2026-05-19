"""Tests for the LogRouter raw-logs fan-out consumer."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

from app.parser.log_router import (
    FUNNEL_STREAM,
    RAW_STREAM,
    SYSTEM_STREAM,
    LogRouter,
)
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def _publish_raw(
    redis: RedisClient,
    *,
    level: str = "INFO",
    event_name: str = "",
    service: str = "svc",
) -> None:
    await redis.xadd(
        RAW_STREAM,
        {
            "timestamp": "2024-01-15T10:00:00Z",
            "level": level,
            "service": service,
            "message": "ok",
            "user_id": "",
            "session_id": "",
            "event_name": event_name,
            "metadata": b"{}",
            "request_id": "test-req-id",
        },
    )


async def _run_for(router: LogRouter, seconds: float) -> None:
    """Run the router for ``seconds``, then signal stop and wait gracefully."""
    task = asyncio.create_task(router.run())
    try:
        await asyncio.sleep(seconds)
    finally:
        await router.stop()
        # Give the consumer up to 2s to exit cleanly after stop() (one block window).
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


# ─── Routing ─────────────────────────────────────────────────────────────────


async def test_error_routes_to_system_stream(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login", "purchase"}, start_id="0")
    await _publish_raw(redis, level="ERROR")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(SYSTEM_STREAM) == 1
    assert await fake_redis.xlen(FUNNEL_STREAM) == 0


async def test_warn_routes_to_system_stream(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login"}, start_id="0")
    await _publish_raw(redis, level="WARN")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(SYSTEM_STREAM) == 1


async def test_funnel_event_routes_to_funnel_stream(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login", "purchase"}, start_id="0")
    await _publish_raw(redis, level="INFO", event_name="login")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(FUNNEL_STREAM) == 1
    assert await fake_redis.xlen(SYSTEM_STREAM) == 0


async def test_event_matches_both_streams(fake_redis: FakeRedis) -> None:
    """An ERROR with a funnel event_name routes to both streams."""
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"checkout_started"}, start_id="0")
    await _publish_raw(redis, level="ERROR", event_name="checkout_started")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(SYSTEM_STREAM) == 1
    assert await fake_redis.xlen(FUNNEL_STREAM) == 1


async def test_info_with_no_funnel_event_routes_nowhere(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login"}, start_id="0")
    await _publish_raw(redis, level="INFO", event_name="")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(SYSTEM_STREAM) == 0
    assert await fake_redis.xlen(FUNNEL_STREAM) == 0


async def test_unknown_funnel_event_filtered(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login"}, start_id="0")
    await _publish_raw(redis, level="INFO", event_name="other_event")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(FUNNEL_STREAM) == 0


async def test_multiple_events_batched(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login"}, start_id="0")
    for i in range(20):
        await _publish_raw(redis, level="ERROR", service=f"svc-{i}")
    await _run_for(router, 0.5)
    assert await fake_redis.xlen(SYSTEM_STREAM) == 20


# ─── Resilience ──────────────────────────────────────────────────────────────


async def test_iteration_failure_restarts_with_backoff(fake_redis: FakeRedis) -> None:
    """An exception in one iteration must not kill the consumer."""
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login"}, start_id="0")

    call_count = {"n": 0}

    original = router._iteration

    async def flaky_iteration() -> None:
        call_count["n"] += 1
        if call_count["n"] == 1:
            msg = "transient"
            raise RuntimeError(msg)
        await original()

    with patch.object(router, "_iteration", new=flaky_iteration):
        await _publish_raw(redis, level="ERROR")
        await _run_for(router, 2.0)

    assert call_count["n"] >= 2
    assert await fake_redis.xlen(SYSTEM_STREAM) == 1


async def test_cancellation_propagates_cleanly(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events=set(), start_id="0")

    task = asyncio.create_task(router.run())
    await asyncio.sleep(0.05)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    assert task.cancelled() or task.done()


# ─── Empty-entry tolerance ──────────────────────────────────────────────────


async def test_empty_entry_skipped(fake_redis: FakeRedis) -> None:
    redis = _wrap(fake_redis)
    router = LogRouter(redis, funnel_events={"login"}, start_id="0")

    # Force xread to return an entry with empty fields, then [] afterwards.
    side_effect = [
        [(RAW_STREAM.encode(), [(b"1-0", {})])],
        [],
    ]
    with patch.object(redis, "xread", new=AsyncMock(side_effect=side_effect + [[]] * 100)):
        await _run_for(router, 0.3)

    # Empty entry should not produce any downstream output.
    assert await fake_redis.xlen(SYSTEM_STREAM) == 0
    assert await fake_redis.xlen(FUNNEL_STREAM) == 0
