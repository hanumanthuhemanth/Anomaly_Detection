"""Tests for GET /dashboard/alerts/:id (single alert detail)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.dashboard.alerts_router import router as alerts_router
from app.detection.alert import Alert
from app.security.jwt import create_access_token
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


def _alert(service: str = "svc") -> Alert:
    a = Alert.from_score(
        type="log",
        service=service,
        score=0.95,
        description="rate spike",
        timestamp=datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC),
    )
    assert a is not None
    return a


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "test-api-key-32-hex-chars-AAAAAAAAAAAAAAAAA")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "u")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")
    monkeypatch.setenv("EMAIL_TO", "to@example.test")
    monkeypatch.setenv("MODEL_DIR", "/tmp/anomaly-test-detail/models")
    monkeypatch.setenv("LOG_BUFFER_DIR", "/tmp/anomaly-test-detail/logs")
    monkeypatch.setenv("ALERT_DB_PATH", "/tmp/anomaly-test-detail/alerts.db")
    monkeypatch.setenv("HISTORY_DIR", "/tmp/anomaly-test-detail/history")
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


@pytest.fixture
def store(fake_redis: FakeRedis, archive: SqliteArchive) -> AlertStore:
    return AlertStore(_wrap(fake_redis), archive)


@pytest.fixture
def app_(store: AlertStore, archive: SqliteArchive) -> FastAPI:
    app = FastAPI()
    app.state.alert_store = store
    app.state.alert_archive = archive
    app.include_router(alerts_router)
    return app


@pytest.fixture
async def client(app_: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app_)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _auth() -> dict[str, str]:
    token = create_access_token("admin")
    return {"Authorization": f"Bearer {token}"}


async def test_detail_requires_jwt(client: AsyncClient) -> None:
    r = await client.get(f"/dashboard/alerts/{uuid4()}")
    assert r.status_code == 401


async def test_detail_from_hot_tier(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert(service="hot-svc")
    await store.write(a)
    r = await client.get(f"/dashboard/alerts/{a.id}", headers=_auth())
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == str(a.id)
    assert body["service"] == "hot-svc"


async def test_detail_from_cold_tier(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    a = _alert(service="cold-svc")
    await archive.insert(a)
    r = await client.get(f"/dashboard/alerts/{a.id}", headers=_auth())
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "cold-svc"


async def test_detail_unknown_id_returns_404(client: AsyncClient) -> None:
    r = await client.get(f"/dashboard/alerts/{uuid4()}", headers=_auth())
    assert r.status_code == 404
    assert r.json()["detail"] == "alert not found"


async def test_detail_invalid_uuid_returns_422(client: AsyncClient) -> None:
    r = await client.get("/dashboard/alerts/not-a-uuid", headers=_auth())
    assert r.status_code == 422


async def test_detail_includes_all_alert_fields(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert()
    await store.write(a)
    body = (await client.get(f"/dashboard/alerts/{a.id}", headers=_auth())).json()
    for field in (
        "id",
        "timestamp",
        "type",
        "service",
        "score",
        "severity",
        "description",
        "created_at",
    ):
        assert field in body
