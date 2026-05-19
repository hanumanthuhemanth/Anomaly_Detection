"""Phase 1 end-to-end: POST /ingest → raw-logs → fan-out to system + funnel streams.

This test is the canonical happy-path proof that all Phase 1 components compose:
config → middleware → /ingest → Redis → LogRouter → downstream streams.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.parser.log_router import FUNNEL_STREAM, RAW_STREAM, SYSTEM_STREAM

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fakeredis.aioredis import FakeRedis
    from fastapi import FastAPI


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "phase1-test-key")
    monkeypatch.setenv("JWT_SECRET", "test-jwt")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "u")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")
    monkeypatch.setenv("EMAIL_TO", "to@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "hist"))
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("FUNNEL_EVENTS", "page_view,login,purchase,checkout_started")


@pytest.fixture
async def app_running(fake_redis: FakeRedis) -> AsyncIterator[FastAPI]:
    """Bring up the full app stack with fakeredis backing the pool."""
    from app.main import create_app
    from app.storage.redis_client import RedisClient

    async def _fake_connect(self: RedisClient) -> None:
        self._client = fake_redis

    with patch.object(RedisClient, "connect", autospec=True, side_effect=_fake_connect):
        app = create_app()
        async with app.router.lifespan_context(app):
            yield app


def _payload(level: str, service: str, event_name: str = "") -> dict[str, str]:
    return {
        "timestamp": "2024-01-15T10:00:00Z",
        "level": level,
        "service": service,
        "message": f"test event in {service}",
        "event_name": event_name,
    }


async def test_phase1_full_flow(
    app_running: FastAPI,
    fake_redis: FakeRedis,
) -> None:
    """Post a mixed batch and verify fan-out streams populate as expected."""
    headers = {"Authorization": "Bearer phase1-test-key"}
    transport = ASGITransport(app=app_running)

    # 5 ERROR + 3 funnel-event INFO + 2 INFO with no funnel/error.
    payloads: list[dict[str, str]] = [
        *(_payload("ERROR", f"svc-{i}") for i in range(5)),
        *(
            _payload("INFO", "user-service", event_name=ev)
            for ev in ("login", "purchase", "checkout_started")
        ),
        *(_payload("INFO", "user-service") for _ in range(2)),
    ]

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/ingest", headers=headers, json=payloads)

    assert r.status_code == 202
    assert r.json()["accepted"] == 10
    assert await fake_redis.xlen(RAW_STREAM) == 10

    # Give the LogRouter background task time to fan out.
    for _ in range(20):
        await asyncio.sleep(0.1)
        if await fake_redis.xlen(SYSTEM_STREAM) >= 5 and await fake_redis.xlen(FUNNEL_STREAM) >= 3:
            break

    # 5 ERRORs → system stream; 3 funnel events → funnel stream.
    assert await fake_redis.xlen(SYSTEM_STREAM) == 5
    assert await fake_redis.xlen(FUNNEL_STREAM) == 3


async def test_phase1_no_api_key_returns_401(app_running: FastAPI) -> None:
    transport = ASGITransport(app=app_running)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/ingest", json=_payload("INFO", "svc"))
    assert r.status_code == 401


async def test_phase1_health_works_without_auth(app_running: FastAPI) -> None:
    transport = ASGITransport(app=app_running)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["redis_connected"] is True
