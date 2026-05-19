"""Tests for GET /dashboard/alerts (paginated, filtered hot+cold tier merge)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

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


def _alert(  # noqa: PLR0913
    *,
    service: str = "svc",
    score: float = 0.95,
    severity: str = "HIGH",
    alert_type: str = "log",
    label: str | None = None,
    ts_offset_min: int = 0,
) -> Alert:
    a = Alert.from_score(
        type=alert_type,  # type: ignore[arg-type]
        service=service,
        score=score,
        description="rate spike",
        timestamp=datetime(2024, 1, 15, 10, ts_offset_min, 0, tzinfo=UTC),
    )
    assert a is not None
    assert a.severity == severity
    if label is not None:
        a.label = label  # type: ignore[assignment]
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
    monkeypatch.setenv("MODEL_DIR", "/tmp/anomaly-test-list/models")
    monkeypatch.setenv("LOG_BUFFER_DIR", "/tmp/anomaly-test-list/logs")
    monkeypatch.setenv("ALERT_DB_PATH", "/tmp/anomaly-test-list/alerts.db")
    monkeypatch.setenv("HISTORY_DIR", "/tmp/anomaly-test-list/history")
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


def _auth_headers() -> dict[str, str]:
    token = create_access_token("admin")
    return {"Authorization": f"Bearer {token}"}


async def test_requires_jwt(client: AsyncClient) -> None:
    r = await client.get("/dashboard/alerts")
    assert r.status_code == 401


async def test_empty_returns_zero(client: AsyncClient) -> None:
    r = await client.get("/dashboard/alerts", headers=_auth_headers())
    assert r.status_code == 200
    body = r.json()
    assert body == {"items": [], "total": 0, "page": 1, "limit": 20}


async def test_lists_hot_tier_only(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    for i in range(3):
        await store.write(_alert(service=f"svc-{i}", ts_offset_min=i))
    r = await client.get("/dashboard/alerts", headers=_auth_headers())
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert len(body["items"]) == 3
    # Newest first.
    assert [a["service"] for a in body["items"]] == ["svc-2", "svc-1", "svc-0"]


async def test_lists_cold_tier_only(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    for i in range(3):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    r = await client.get("/dashboard/alerts", headers=_auth_headers())
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert [a["service"] for a in body["items"]] == ["svc-2", "svc-1", "svc-0"]


async def test_merges_hot_and_cold(
    client: AsyncClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    # Hot: ts_offset 10, 11. Cold: ts_offset 0, 1.
    await store.write(_alert(service="hot-a", ts_offset_min=10))
    await store.write(_alert(service="hot-b", ts_offset_min=11))
    await archive.insert(_alert(service="cold-a", ts_offset_min=0))
    await archive.insert(_alert(service="cold-b", ts_offset_min=1))
    r = await client.get("/dashboard/alerts", headers=_auth_headers())
    body = r.json()
    assert body["total"] == 4
    services = [a["service"] for a in body["items"]]
    assert services == ["hot-b", "hot-a", "cold-b", "cold-a"]


async def test_dedupes_overlapping_ids(
    client: AsyncClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    a = _alert(service="dup", ts_offset_min=5)
    await store.write(a)
    await archive.insert(a)
    r = await client.get("/dashboard/alerts", headers=_auth_headers())
    body = r.json()
    assert body["total"] == 1
    assert len(body["items"]) == 1


async def test_filter_by_service(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    await store.write(_alert(service="a", ts_offset_min=0))
    await store.write(_alert(service="b", ts_offset_min=1))
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"service": "a"},
    )
    body = r.json()
    assert body["total"] == 1
    assert body["items"][0]["service"] == "a"


async def test_filter_by_severity(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    await store.write(_alert(score=0.95, severity="HIGH"))
    await store.write(_alert(score=0.80, severity="MEDIUM", ts_offset_min=1))
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"severity": "HIGH"},
    )
    body = r.json()
    assert body["total"] == 1
    assert body["items"][0]["severity"] == "HIGH"


async def test_filter_by_type(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    await archive.insert(_alert(alert_type="log"))
    await archive.insert(_alert(alert_type="funnel", ts_offset_min=1))
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"type": "funnel"},
    )
    body = r.json()
    assert body["total"] == 1
    assert body["items"][0]["type"] == "funnel"


async def test_filter_by_status_label(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    await archive.insert(_alert(label="real"))
    await archive.insert(_alert(label="false", ts_offset_min=1))
    await archive.insert(_alert(label=None, ts_offset_min=2))
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"status": "real"},
    )
    body = r.json()
    assert body["total"] == 1
    assert body["items"][0]["label"] == "real"


async def test_filter_by_date_range(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    for i in range(5):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={
            "date_from": "2024-01-15T10:01:00+00:00",
            "date_to": "2024-01-15T10:03:00+00:00",
        },
    )
    body = r.json()
    assert body["total"] == 3
    services = {a["service"] for a in body["items"]}
    assert services == {"svc-1", "svc-2", "svc-3"}


async def test_invalid_date_range_returns_422(client: AsyncClient) -> None:
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={
            "date_from": "2024-01-15T11:00:00+00:00",
            "date_to": "2024-01-15T10:00:00+00:00",
        },
    )
    assert r.status_code == 422


async def test_limit_capped_at_100(client: AsyncClient) -> None:
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"limit": 1000},
    )
    assert r.status_code == 422


async def test_invalid_page_returns_422(client: AsyncClient) -> None:
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"page": 0},
    )
    assert r.status_code == 422


async def test_pagination_walks_through(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    for i in range(5):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    page1 = (
        await client.get(
            "/dashboard/alerts",
            headers=_auth_headers(),
            params={"page": 1, "limit": 2},
        )
    ).json()
    page2 = (
        await client.get(
            "/dashboard/alerts",
            headers=_auth_headers(),
            params={"page": 2, "limit": 2},
        )
    ).json()
    page3 = (
        await client.get(
            "/dashboard/alerts",
            headers=_auth_headers(),
            params={"page": 3, "limit": 2},
        )
    ).json()
    assert page1["total"] == page2["total"] == page3["total"] == 5
    assert page1["page"] == 1
    assert page2["page"] == 2
    assert page3["page"] == 3
    assert len(page1["items"]) == 2
    assert len(page2["items"]) == 2
    assert len(page3["items"]) == 1
    seen = {a["id"] for page in (page1, page2, page3) for a in page["items"]}
    assert len(seen) == 5


async def test_invalid_severity_returns_422(client: AsyncClient) -> None:
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"severity": "EXTREME"},
    )
    assert r.status_code == 422


async def test_extra_params_rejected(client: AsyncClient) -> None:
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"unknown_field": "x"},
    )
    assert r.status_code == 422


async def test_combined_filters(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    await archive.insert(_alert(service="a", severity="HIGH", score=0.95))
    await archive.insert(
        _alert(service="a", severity="MEDIUM", score=0.80, ts_offset_min=1),
    )
    await archive.insert(
        _alert(service="b", severity="HIGH", score=0.95, ts_offset_min=2),
    )
    r = await client.get(
        "/dashboard/alerts",
        headers=_auth_headers(),
        params={"service": "a", "severity": "HIGH"},
    )
    body = r.json()
    assert body["total"] == 1
    assert body["items"][0]["service"] == "a"
    assert body["items"][0]["severity"] == "HIGH"
