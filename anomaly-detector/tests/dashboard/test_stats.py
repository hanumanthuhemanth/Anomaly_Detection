"""Tests for /dashboard/stats and /dashboard/scores/live SSE."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.dashboard.stats_router import router as stats_router
from app.detection.alert import Alert
from app.detection.threshold import DynamicThreshold
from app.models.predictor import FALLBACK_VERSION, Predictor
from app.models.versioning import ModelVersionStore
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


def _alert(
    *,
    service: str = "svc",
    label: str | None = None,
    minutes_ago: int = 0,
) -> Alert:
    now = datetime.now(tz=UTC)
    a = Alert.from_score(
        type="log",
        service=service,
        score=0.95,
        description="rate spike",
        timestamp=now - timedelta(minutes=minutes_ago),
    )
    assert a is not None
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
    monkeypatch.setenv("MODEL_DIR", "/tmp/anomaly-test-stats/models")
    monkeypatch.setenv("LOG_BUFFER_DIR", "/tmp/anomaly-test-stats/logs")
    monkeypatch.setenv("ALERT_DB_PATH", "/tmp/anomaly-test-stats/alerts.db")
    monkeypatch.setenv("HISTORY_DIR", "/tmp/anomaly-test-stats/history")
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("DASHBOARD_SSE_HEARTBEAT_SEC", "0.05")
    monkeypatch.setenv("DASHBOARD_SSE_DATA_SEC", "0.15")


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
def version_store(tmp_path: Path) -> ModelVersionStore:
    return ModelVersionStore(tmp_path / "models")


@pytest.fixture
def app_(  # noqa: PLR0913
    redis: RedisClient,
    store: AlertStore,
    archive: SqliteArchive,
    version_store: ModelVersionStore,
    fake_redis: FakeRedis,
    tmp_path: Path,
) -> FastAPI:
    fallback_module = __import__(
        "app.detection.statistical_fallback",
        fromlist=["StatisticalFallback"],
    )
    fallback = fallback_module.StatisticalFallback()
    predictor = Predictor(version_store, fallback)
    log_threshold = DynamicThreshold(
        redis,
        stream="log",
        window_days=7,
        default=0.85,
    )
    funnel_threshold = DynamicThreshold(
        redis,
        stream="funnel",
        window_days=7,
        default=0.85,
    )
    app = FastAPI()
    app.state.redis = redis
    app.state.alert_store = store
    app.state.alert_archive = archive
    app.state.predictor = predictor
    app.state.version_store = version_store
    app.state.log_threshold = log_threshold
    app.state.funnel_threshold = funnel_threshold
    app.include_router(stats_router)
    # Unused but referenced for setup completeness
    _ = (fake_redis, tmp_path)
    return app


@pytest.fixture
async def client(app_: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app_)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _auth() -> dict[str, str]:
    token = create_access_token("admin")
    return {"Authorization": f"Bearer {token}"}


# ── Stats endpoint ──────────────────────────────────────────────────────


async def test_stats_requires_jwt(client: AsyncClient) -> None:
    r = await client.get("/dashboard/stats")
    assert r.status_code == 401


async def test_stats_empty_returns_zeros(client: AsyncClient) -> None:
    r = await client.get("/dashboard/stats", headers=_auth())
    assert r.status_code == 200
    body = r.json()
    assert body["today_total"] == 0
    assert body["today_real"] == 0
    assert body["today_false"] == 0
    assert body["false_alarm_rate"] == 0.0
    assert body["model_version"] == FALLBACK_VERSION
    assert body["last_retrain_ts"] is None


async def test_stats_counts_today_alerts(
    client: AsyncClient,
    store: AlertStore,
) -> None:
    await store.write(_alert(label="real"))
    await store.write(_alert(label="real"))
    await store.write(_alert(label="false"))
    await store.write(_alert(label=None))
    r = await client.get("/dashboard/stats", headers=_auth())
    body = r.json()
    assert body["today_total"] == 4
    assert body["today_real"] == 2
    assert body["today_false"] == 1
    # 1 false / (2 real + 1 false) = 0.333…
    assert body["false_alarm_rate"] == pytest.approx(1 / 3, rel=1e-4)


async def test_stats_excludes_yesterday(
    client: AsyncClient,
    archive: SqliteArchive,
) -> None:
    yesterday = datetime.now(tz=UTC) - timedelta(days=1)
    old = Alert.from_score(
        type="log",
        service="old",
        score=0.95,
        description="old",
        timestamp=yesterday,
    )
    assert old is not None
    await archive.insert(old)
    await archive.insert(_alert(label="real", minutes_ago=10))
    r = await client.get("/dashboard/stats", headers=_auth())
    body = r.json()
    assert body["today_total"] == 1
    assert body["today_real"] == 1


async def test_stats_merges_hot_and_cold(
    client: AsyncClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    await store.write(_alert(label="real", minutes_ago=5))
    await archive.insert(_alert(label="false", minutes_ago=10))
    r = await client.get("/dashboard/stats", headers=_auth())
    body = r.json()
    assert body["today_total"] == 2
    assert body["today_real"] == 1
    assert body["today_false"] == 1
    assert body["false_alarm_rate"] == 0.5


async def test_stats_dedupes_overlapping_alerts(
    client: AsyncClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    a = _alert(label="real", minutes_ago=5)
    await store.write(a)
    await archive.insert(a)
    r = await client.get("/dashboard/stats", headers=_auth())
    body = r.json()
    assert body["today_total"] == 1


async def test_stats_model_version_reflects_predictor(
    client: AsyncClient,
    app_: FastAPI,
) -> None:
    # Replace the predictor's version attribute to simulate a loaded model.
    predictor: Predictor = app_.state.predictor
    predictor._version = "model_20260519_weekly.pt"
    r = await client.get("/dashboard/stats", headers=_auth())
    assert r.json()["model_version"] == "model_20260519_weekly.pt"


# ── SSE endpoint ────────────────────────────────────────────────────────


async def test_sse_requires_jwt(client: AsyncClient) -> None:
    r = await client.get("/dashboard/scores/live")
    # StreamingResponse path: get_current_user raises 401 before we stream.
    assert r.status_code == 401


# ── SSE generator (tested directly — httpx ASGITransport waits for end-of-
#    body before resolving aclose(), which an unbounded SSE stream never
#    sends. The route's wiring is covered by ``test_sse_requires_jwt``; the
#    streaming behavior is covered below by exercising the generator.) ──


async def _drain(gen: object, count: int) -> list[bytes]:
    """Collect up to ``count`` chunks from an async generator, then close it."""
    chunks: list[bytes] = []
    try:
        for _ in range(count):
            chunk: bytes = await gen.__anext__()  # type: ignore[attr-defined]
            chunks.append(chunk)
    finally:
        await gen.aclose()  # type: ignore[attr-defined]
    return chunks


async def test_sse_first_emission_is_data(redis: RedisClient) -> None:
    from app.dashboard.stats_router import _sse_generator

    await redis.zadd("scores:log", {"100:0.42": 100.0})
    await redis.zadd("scores:funnel", {"100:0.11": 100.0})
    log_t = DynamicThreshold(redis, stream="log", window_days=7, default=0.85)
    funnel_t = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.85)

    gen = _sse_generator(log_t, funnel_t, heartbeat_sec=0.05, data_sec=0.15)
    chunks = await _drain(gen, 1)
    assert len(chunks) == 1
    assert chunks[0].startswith(b"data: ")
    payload = json.loads(chunks[0].removeprefix(b"data: ").removesuffix(b"\n\n"))
    assert payload["log_score"] == pytest.approx(0.42)
    assert payload["funnel_score"] == pytest.approx(0.11)
    assert "log_threshold" in payload
    assert "funnel_threshold" in payload
    assert "ts" in payload


async def test_sse_alternates_heartbeat_and_data(redis: RedisClient) -> None:
    from app.dashboard.stats_router import _sse_generator

    log_t = DynamicThreshold(redis, stream="log", window_days=7, default=0.85)
    funnel_t = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.85)

    # heartbeat=0.05, data=0.15 → emit pattern: data, hb, hb, data, hb, hb, data
    gen = _sse_generator(log_t, funnel_t, heartbeat_sec=0.05, data_sec=0.15)
    chunks = await _drain(gen, 5)
    assert chunks[0].startswith(b"data: ")
    assert chunks[1] == b": heartbeat\n\n"
    assert chunks[2] == b": heartbeat\n\n"
    assert chunks[3].startswith(b"data: ")
    assert chunks[4] == b": heartbeat\n\n"


async def test_sse_null_scores_when_zsets_empty(redis: RedisClient) -> None:
    from app.dashboard.stats_router import _sse_generator

    log_t = DynamicThreshold(redis, stream="log", window_days=7, default=0.85)
    funnel_t = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.85)
    gen = _sse_generator(log_t, funnel_t, heartbeat_sec=0.05, data_sec=0.15)
    chunks = await _drain(gen, 1)
    payload = json.loads(chunks[0].removeprefix(b"data: ").removesuffix(b"\n\n"))
    assert payload["log_score"] is None
    assert payload["funnel_score"] is None


async def test_sse_cancellation_is_propagated(redis: RedisClient) -> None:
    """Client disconnect (CancelledError) must propagate cleanly out of the gen."""
    from app.dashboard.stats_router import _sse_generator

    log_t = DynamicThreshold(redis, stream="log", window_days=7, default=0.85)
    funnel_t = DynamicThreshold(redis, stream="funnel", window_days=7, default=0.85)
    gen = _sse_generator(log_t, funnel_t, heartbeat_sec=10.0, data_sec=60.0)
    # Pull the first event so the generator parks on asyncio.sleep.
    await gen.__anext__()
    # aclose triggers CancelledError inside the generator.
    await gen.aclose()  # must not raise
