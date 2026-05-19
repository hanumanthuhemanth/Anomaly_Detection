"""Phase 2 end-to-end: POST /ingest → Drain3-enriched fan-out streams.

Proves that the LogRouter, wired with a Drain3Parser via lifespan, decorates
each downstream entry with a non-empty ``template_id`` derived from the
incoming log message.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.parser.log_router import FUNNEL_STREAM, SYSTEM_STREAM

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fakeredis.aioredis import FakeRedis
    from fastapi import FastAPI


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "phase2-key")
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
    monkeypatch.setenv("FUNNEL_EVENTS", "page_view,login,purchase")


@pytest.fixture
async def app_running(fake_redis: FakeRedis) -> AsyncIterator[FastAPI]:
    from app.main import create_app
    from app.storage.redis_client import RedisClient

    async def _fake_connect(self: RedisClient) -> None:
        self._client = fake_redis

    with patch.object(RedisClient, "connect", autospec=True, side_effect=_fake_connect):
        app = create_app()
        async with app.router.lifespan_context(app):
            yield app


async def test_template_id_added_to_fanout_payloads(
    app_running: FastAPI,
    fake_redis: FakeRedis,
) -> None:
    """An ERROR event flowing through /ingest must end up in stream:system-logs
    with a non-empty template_id field added by Drain3.
    """
    headers = {"Authorization": "Bearer phase2-key"}
    transport = ASGITransport(app=app_running)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/ingest",
            headers=headers,
            json={
                "timestamp": "2024-01-15T10:00:00Z",
                "level": "ERROR",
                "service": "payment-service",
                "message": "gateway timeout after 12ms",
            },
        )
    assert r.status_code == 202

    # Allow the LogRouter background task to process.
    for _ in range(20):
        await asyncio.sleep(0.1)
        if await fake_redis.xlen(SYSTEM_STREAM) >= 1:
            break

    entries = await fake_redis.xrange(SYSTEM_STREAM)
    assert entries
    _, fields = entries[0]
    assert b"template_id" in fields
    template_id_value = int(fields[b"template_id"].decode())
    # 0 is UNK; any real template gets a positive id.
    assert template_id_value > 0


async def test_funnel_event_also_gets_template_id(
    app_running: FastAPI,
    fake_redis: FakeRedis,
) -> None:
    headers = {"Authorization": "Bearer phase2-key"}
    transport = ASGITransport(app=app_running)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/ingest",
            headers=headers,
            json={
                "timestamp": "2024-01-15T10:00:00Z",
                "level": "INFO",
                "service": "auth-service",
                "message": "user u_42 logged in",
                "event_name": "login",
            },
        )

    for _ in range(20):
        await asyncio.sleep(0.1)
        if await fake_redis.xlen(FUNNEL_STREAM) >= 1:
            break

    entries = await fake_redis.xrange(FUNNEL_STREAM)
    assert entries
    _, fields = entries[0]
    assert b"template_id" in fields
