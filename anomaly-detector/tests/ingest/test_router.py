"""Tests for the POST /ingest endpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.ingest.router import RAW_STREAM, router
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


@pytest.fixture
async def app_and_client(fake_redis: FakeRedis) -> AsyncIterator[tuple[FastAPI, AsyncClient]]:
    app = FastAPI()
    app.include_router(router)
    app.state.redis = _wrap(fake_redis)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield app, client


def _payload(service: str = "svc", level: str = "INFO") -> dict[str, str]:
    return {
        "timestamp": "2024-01-15T10:00:00Z",
        "level": level,
        "service": service,
        "message": "hello",
    }


async def test_single_event_accepted(
    app_and_client: tuple[FastAPI, AsyncClient],
    fake_redis: FakeRedis,
) -> None:
    _, client = app_and_client
    r = await client.post("/ingest", json=_payload())
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == 1
    assert body["status"] == "received"
    assert "request_id" in body
    assert "X-Request-Id" in r.headers
    assert await fake_redis.xlen(RAW_STREAM) == 1


async def test_batch_accepted(
    app_and_client: tuple[FastAPI, AsyncClient],
    fake_redis: FakeRedis,
) -> None:
    _, client = app_and_client
    payload = [_payload(service=f"svc-{i}") for i in range(50)]
    r = await client.post("/ingest", json=payload)
    assert r.status_code == 202
    assert r.json()["accepted"] == 50
    assert await fake_redis.xlen(RAW_STREAM) == 50


async def test_invalid_payload_returns_422(
    app_and_client: tuple[FastAPI, AsyncClient],
) -> None:
    _, client = app_and_client
    r = await client.post("/ingest", json={"missing": "fields"})
    assert r.status_code == 422


async def test_oversized_batch_returns_422(
    app_and_client: tuple[FastAPI, AsyncClient],
) -> None:
    _, client = app_and_client
    payload = [_payload() for _ in range(1001)]
    r = await client.post("/ingest", json=payload)
    assert r.status_code == 422


async def test_redis_error_returns_503(
    app_and_client: tuple[FastAPI, AsyncClient],
) -> None:
    app, client = app_and_client
    with patch.object(
        app.state.redis,
        "pipeline",
        side_effect=RedisConnectionError("redis is down"),
    ):
        r = await client.post("/ingest", json=_payload())
    assert r.status_code == 503
    assert r.json() == {"detail": "redis unavailable"}


async def test_redis_unset_returns_503() -> None:
    """If app.state.redis is missing, the endpoint reports 503 instead of crashing."""
    app = FastAPI()
    app.include_router(router)
    # Note: NO app.state.redis assigned.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/ingest", json=_payload())
    assert r.status_code == 503


async def test_pipeline_timeout_returns_503(
    app_and_client: tuple[FastAPI, AsyncClient],
) -> None:
    app, client = app_and_client
    with patch.object(app.state.redis, "pipeline", side_effect=TimeoutError):
        r = await client.post("/ingest", json=_payload())
    assert r.status_code == 503


async def test_request_id_propagates_to_stream(
    app_and_client: tuple[FastAPI, AsyncClient],
    fake_redis: FakeRedis,
) -> None:
    _, client = app_and_client
    r = await client.post("/ingest", json=_payload())
    request_id = r.json()["request_id"]
    entries = await fake_redis.xrange(RAW_STREAM)
    assert entries
    _entry_id, fields = entries[0]
    assert fields[b"request_id"].decode() == request_id


async def test_metadata_serialized_as_json(
    app_and_client: tuple[FastAPI, AsyncClient],
    fake_redis: FakeRedis,
) -> None:
    _, client = app_and_client
    payload = _payload()
    payload["metadata"] = {"k": "v", "n": "42"}  # type: ignore[assignment]
    r = await client.post("/ingest", json=payload)
    assert r.status_code == 202
    entries = await fake_redis.xrange(RAW_STREAM)
    _entry_id, fields = entries[0]
    assert b'"k":"v"' in fields[b"metadata"]
