"""Tests for POST /dashboard/alerts/:id/feedback."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.dashboard.alerts_router import (
    FEEDBACK_BUFFER_KEY,
)
from app.dashboard.alerts_router import (
    router as alerts_router,
)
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
    monkeypatch.setenv("MODEL_DIR", "/tmp/anomaly-test-feedback/models")
    monkeypatch.setenv("LOG_BUFFER_DIR", "/tmp/anomaly-test-feedback/logs")
    monkeypatch.setenv("ALERT_DB_PATH", "/tmp/anomaly-test-feedback/alerts.db")
    monkeypatch.setenv("HISTORY_DIR", "/tmp/anomaly-test-feedback/history")
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


@pytest.fixture
def redis(fake_redis: FakeRedis) -> RedisClient:
    return _wrap(fake_redis)


@pytest.fixture
def store(redis: RedisClient, archive: SqliteArchive) -> AlertStore:
    return AlertStore(redis, archive)


@pytest.fixture
def app_(
    redis: RedisClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> FastAPI:
    app = FastAPI()
    app.state.redis = redis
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


async def test_feedback_requires_jwt(client: AsyncClient) -> None:
    r = await client.post(
        f"/dashboard/alerts/{uuid4()}/feedback",
        json={"label": "real"},
    )
    assert r.status_code == 401


async def test_feedback_unknown_id_returns_404(client: AsyncClient) -> None:
    r = await client.post(
        f"/dashboard/alerts/{uuid4()}/feedback",
        headers=_auth(),
        json={"label": "real"},
    )
    assert r.status_code == 404


async def test_feedback_invalid_label_returns_422(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert()
    await store.write(a)
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "maybe"},
    )
    assert r.status_code == 422


async def test_feedback_missing_body_returns_422(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert()
    await store.write(a)
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={},
    )
    assert r.status_code == 422


async def test_feedback_extra_fields_rejected(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert()
    await store.write(a)
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "real", "extra": "x"},
    )
    assert r.status_code == 422


async def test_feedback_invalid_uuid_returns_422(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/alerts/not-a-uuid/feedback",
        headers=_auth(),
        json={"label": "real"},
    )
    assert r.status_code == 422


async def test_feedback_sets_label_in_hot_tier(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert()
    await store.write(a)
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "real"},
    )
    assert r.status_code == 200
    assert r.json()["label"] == "real"
    reloaded = await store.read(a.id)
    assert reloaded is not None
    assert reloaded.label == "real"


async def test_feedback_sets_label_in_cold_tier(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    a = _alert()
    await archive.insert(a)
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "false"},
    )
    assert r.status_code == 200
    assert r.json()["label"] == "false"


async def test_feedback_idempotent(
    client: AsyncClient,
    store: AlertStore,
    redis: RedisClient,
) -> None:
    a = _alert()
    await store.write(a)
    for _ in range(3):
        r = await client.post(
            f"/dashboard/alerts/{a.id}/feedback",
            headers=_auth(),
            json={"label": "real"},
        )
        assert r.status_code == 200
        assert r.json()["label"] == "real"
    # ZSET member is "{id}:{label}" so repeated same-label posts collapse
    # to a single entry (score replaces, no duplicate row).
    members = await redis.zrange(FEEDBACK_BUFFER_KEY, 0, -1)
    assert len(members) == 1


async def test_feedback_records_in_redis_buffer(
    client: AsyncClient,
    store: AlertStore,
    redis: RedisClient,
) -> None:
    a = _alert()
    await store.write(a)
    await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "real"},
    )
    members = await redis.zrange(FEEDBACK_BUFFER_KEY, 0, -1)
    assert any(f"{a.id}:real".encode() == m for m in members)


async def test_feedback_relabel_does_record(
    client: AsyncClient,
    store: AlertStore,
    redis: RedisClient,
) -> None:
    a = _alert()
    await store.write(a)
    await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "real"},
    )
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": "false"},
    )
    assert r.status_code == 200
    assert r.json()["label"] == "false"
    members = await redis.zrange(FEEDBACK_BUFFER_KEY, 0, -1)
    decoded = {m.decode() if isinstance(m, bytes) else str(m) for m in members}
    assert f"{a.id}:real" in decoded
    assert f"{a.id}:false" in decoded


@pytest.mark.parametrize("label", ["real", "false", "ignore"])
async def test_feedback_accepts_all_valid_labels(
    label: str,
    client: AsyncClient,
    store: AlertStore,
) -> None:
    a = _alert()
    await store.write(a)
    r = await client.post(
        f"/dashboard/alerts/{a.id}/feedback",
        headers=_auth(),
        json={"label": label},
    )
    assert r.status_code == 200
    assert r.json()["label"] == label
