"""Integration tests for the FastAPI app: startup, lifespan, /health, /ingest end-to-end."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fakeredis.aioredis import FakeRedis
    from fastapi import FastAPI


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Set required env + reset settings singleton."""
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("JWT_SECRET", "test-secret")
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


@pytest.fixture
async def app_with_fake_redis(fake_redis: FakeRedis) -> AsyncIterator[FastAPI]:
    """Build the app and substitute its Redis pool with fakeredis for the test."""
    from app.main import create_app
    from app.storage.redis_client import RedisClient

    # Patch RedisClient.connect to use the fake redis instead of a real one.
    with patch.object(RedisClient, "connect", autospec=True) as mock_connect:

        async def _fake_connect(self: RedisClient) -> None:
            self._client = fake_redis

        mock_connect.side_effect = _fake_connect
        app = create_app()
        # Run the lifespan startup manually so app.state is populated.
        async with app.router.lifespan_context(app):
            yield app


# ─── Startup + health ────────────────────────────────────────────────────────


async def test_health_returns_ok_when_redis_up(app_with_fake_redis: FastAPI) -> None:
    transport = ASGITransport(app=app_with_fake_redis)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["redis_connected"] is True
    assert body["env"] == "dev"
    assert body["uptime_sec"] >= 0


async def test_health_reports_degraded_when_redis_down(app_with_fake_redis: FastAPI) -> None:
    # Force ping to return False.
    with patch.object(app_with_fake_redis.state.redis, "ping", return_value=False):
        transport = ASGITransport(app=app_with_fake_redis)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert body["redis_connected"] is False


# ─── Auth + middleware order ─────────────────────────────────────────────────


async def test_ingest_requires_api_key(app_with_fake_redis: FastAPI) -> None:
    transport = ASGITransport(app=app_with_fake_redis)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/ingest",
            json={
                "timestamp": "2024-01-15T10:00:00Z",
                "level": "INFO",
                "service": "svc",
                "message": "ok",
            },
        )
    assert r.status_code == 401


async def test_ingest_with_correct_key_succeeds(app_with_fake_redis: FastAPI) -> None:
    transport = ASGITransport(app=app_with_fake_redis)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/ingest",
            headers={"Authorization": "Bearer test-key"},
            json={
                "timestamp": "2024-01-15T10:00:00Z",
                "level": "INFO",
                "service": "svc",
                "message": "ok",
            },
        )
    assert r.status_code == 202


async def test_health_exempt_from_api_key(app_with_fake_redis: FastAPI) -> None:
    transport = ASGITransport(app=app_with_fake_redis)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")  # no auth header
    assert r.status_code == 200


# ─── Lifespan: missing Redis at startup must raise ───────────────────────────


async def test_startup_fails_loudly_when_redis_unreachable() -> None:
    """If RedisClient.connect raises at startup, the lifespan must propagate."""
    from app.main import create_app
    from app.storage.redis_client import RedisClient

    async def _broken_connect(self: RedisClient) -> None:
        msg = "no redis"
        raise RuntimeError(msg)

    with patch.object(RedisClient, "connect", autospec=True, side_effect=_broken_connect):
        app = create_app()
        with pytest.raises(RuntimeError, match="no redis"):
            async with app.router.lifespan_context(app):
                pass  # pragma: no cover
