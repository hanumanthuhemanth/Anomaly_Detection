"""Tests for the nightly retention job (T8.5)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from app.detection.alert import Alert
from app.parser.log_router import FUNNEL_STREAM, RAW_STREAM, SYSTEM_STREAM
from app.scheduler.retention import RetentionJob
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


def _alert(ts: datetime, *, service: str = "svc") -> Alert:
    return Alert(
        timestamp=ts,
        type="log",
        service=service,
        score=0.95,
        severity="HIGH",
        description="x",
    )


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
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
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "hist"))
    monkeypatch.setenv("ALLOWED_IPS", "")


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


@pytest.fixture
def store(fake_redis: FakeRedis, archive: SqliteArchive) -> AlertStore:
    return AlertStore(_wrap(fake_redis), archive)


@pytest.fixture
def retention(
    fake_redis: FakeRedis,
    store: AlertStore,
    archive: SqliteArchive,
) -> RetentionJob:
    from app.config import get_settings

    return RetentionJob(_wrap(fake_redis), store, archive, get_settings())


# ── 1. Redis → SQLite migration ─────────────────────────────────────────


async def test_old_redis_alert_archived_to_sqlite(
    retention: RetentionJob,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    """Alert older than retention_redis_hot_days moves to SQLite."""
    now = datetime.now(tz=UTC)
    old = _alert(now - timedelta(days=10))
    fresh = _alert(now - timedelta(hours=1), service="recent")
    await store.write(old)
    await store.write(fresh)
    outcome = await retention.run(now=now)
    assert outcome.redis_archived == 1
    # Old alert lives in SQLite now.
    archived = await archive.get(str(old.id))
    assert archived is not None
    assert archived.service == "svc"
    # Fresh alert still in Redis hot tier.
    fresh_reloaded = await store.read(fresh.id)
    assert fresh_reloaded is not None


async def test_old_alert_removed_from_redis_after_archive(
    retention: RetentionJob,
    store: AlertStore,
    fake_redis: FakeRedis,
) -> None:
    now = datetime.now(tz=UTC)
    old = _alert(now - timedelta(days=10))
    await store.write(old)
    await retention.run(now=now)
    assert await fake_redis.exists(f"alerts:{old.id}") == 0
    members = await fake_redis.zrange("alert_list", 0, -1)
    decoded = {m.decode() if isinstance(m, bytes) else str(m) for m in members}
    assert str(old.id) not in decoded


async def test_no_archive_when_only_fresh_alerts(
    retention: RetentionJob,
    store: AlertStore,
) -> None:
    now = datetime.now(tz=UTC)
    fresh = _alert(now - timedelta(hours=1))
    await store.write(fresh)
    outcome = await retention.run(now=now)
    assert outcome.redis_archived == 0


# ── 2. SQLite delete ────────────────────────────────────────────────────


async def test_old_sqlite_rows_deleted(
    retention: RetentionJob,
    archive: SqliteArchive,
) -> None:
    now = datetime.now(tz=UTC)
    ancient = _alert(now - timedelta(days=200))
    recent = _alert(now - timedelta(days=10), service="recent")
    await archive.insert(ancient)
    await archive.insert(recent)
    outcome = await retention.run(now=now)
    assert outcome.sqlite_deleted == 1
    assert await archive.get(str(ancient.id)) is None
    assert await archive.get(str(recent.id)) is not None


# ── 3. Stream trim ──────────────────────────────────────────────────────


async def test_streams_trimmed_to_keep_recent_only(
    retention: RetentionJob,
    fake_redis: FakeRedis,
) -> None:
    """Old stream entries beyond retention_stream_keep_days are dropped."""
    now = datetime.now(tz=UTC)
    old_ms = int((now - timedelta(days=30)).timestamp() * 1000)
    fresh_ms = int((now - timedelta(hours=1)).timestamp() * 1000)
    for stream in (RAW_STREAM, SYSTEM_STREAM, FUNNEL_STREAM):
        await fake_redis.xadd(stream, {"k": "old"}, id=f"{old_ms}-0")
        await fake_redis.xadd(stream, {"k": "new"}, id=f"{fresh_ms}-0")
    outcome = await retention.run(now=now)
    for stream in (RAW_STREAM, SYSTEM_STREAM, FUNNEL_STREAM):
        assert outcome.stream_trimmed[stream] == 1
        assert await fake_redis.xlen(stream) == 1


# ── 4. feedback_buffer trim ─────────────────────────────────────────────


async def test_old_feedback_entries_dropped(
    retention: RetentionJob,
    fake_redis: FakeRedis,
) -> None:
    now = datetime.now(tz=UTC)
    cutoff_seconds = (now - timedelta(days=60)).timestamp()
    fresh_seconds = (now - timedelta(days=10)).timestamp()
    await fake_redis.zadd("feedback_buffer", {"alert-a:real": cutoff_seconds})
    await fake_redis.zadd("feedback_buffer", {"alert-b:false": fresh_seconds})
    outcome = await retention.run(now=now)
    assert outcome.feedback_trimmed == 1
    remaining = await fake_redis.zrange("feedback_buffer", 0, -1)
    decoded = {m.decode() if isinstance(m, bytes) else str(m) for m in remaining}
    assert decoded == {"alert-b:false"}


# ── Concurrency ─────────────────────────────────────────────────────────


async def test_concurrent_runs_serialize(
    retention: RetentionJob,
) -> None:
    import asyncio

    started: list[float] = []
    finished: list[float] = []
    real_run = retention._migrate_redis_to_sqlite

    async def _slow(now: datetime) -> int:
        started.append(asyncio.get_event_loop().time())
        await asyncio.sleep(0.05)
        finished.append(asyncio.get_event_loop().time())
        return await real_run(now)

    retention._migrate_redis_to_sqlite = _slow  # type: ignore[assignment]
    await asyncio.gather(retention.run(), retention.run())
    assert started[1] >= finished[0]


# ── Outcome shape ───────────────────────────────────────────────────────


async def test_outcome_records_started_and_duration(
    retention: RetentionJob,
) -> None:
    moment = datetime(2026, 5, 19, 3, 0, tzinfo=UTC)
    outcome = await retention.run(now=moment)
    assert outcome.started_at == moment
    assert outcome.duration_sec >= 0.0
