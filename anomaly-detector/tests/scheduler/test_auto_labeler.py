"""Tests for the auto-labeler weak-supervision pass."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from app.detection.alert import Alert, AlertLabel
from app.parser.log_router import SYSTEM_STREAM
from app.scheduler.auto_labeler import AutoLabeler
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


def _alert(
    *,
    minutes_ago: int = 0,
    label: AlertLabel | None = None,
    auto_label: str | None = None,
    service: str = "svc",
) -> Alert:
    a = Alert(
        timestamp=datetime.now(tz=UTC) - timedelta(minutes=minutes_ago),
        type="log",
        service=service,
        score=0.95,
        severity="HIGH",
        description="x",
    )
    if label is not None:
        a.label = label
    if auto_label is not None:
        a.auto_label = auto_label  # type: ignore[assignment]
    return a


async def _push_error(redis: RedisClient, ts_ms: int, level: str = "ERROR") -> None:
    fake = redis._client
    assert fake is not None
    await fake.xadd(SYSTEM_STREAM, {"level": level, "service": "svc"}, id=f"{ts_ms}-0")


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
    monkeypatch.setenv("AUTO_LABEL_ERROR_THRESHOLD", "5")
    monkeypatch.setenv("AUTO_LABEL_WINDOW_SEC", "1800")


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
def labeler(
    redis: RedisClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> AutoLabeler:
    from app.config import get_settings

    return AutoLabeler(redis, store, archive, get_settings())


async def test_labels_real_when_error_burst_follows(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
) -> None:
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    # 10 ERRORs after the alert → over threshold 5.
    for i in range(10):
        await _push_error(redis, base_ms + (i + 1) * 1000)
    written = await labeler.label_unlabeled()
    assert written == 1
    reloaded = await store.read(alert.id)
    assert reloaded is not None
    assert reloaded.auto_label == "real"


async def test_labels_false_when_no_error_burst(
    labeler: AutoLabeler,
    store: AlertStore,
) -> None:
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    written = await labeler.label_unlabeled()
    assert written == 1
    reloaded = await store.read(alert.id)
    assert reloaded is not None
    assert reloaded.auto_label == "false"


async def test_skips_alert_with_human_label(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
) -> None:
    alert = _alert(minutes_ago=10, label="real")
    await store.write(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    for i in range(10):
        await _push_error(redis, base_ms + (i + 1) * 1000)
    written = await labeler.label_unlabeled()
    assert written == 0
    reloaded = await store.read(alert.id)
    assert reloaded is not None
    # Human label kept; auto_label stays unset.
    assert reloaded.label == "real"
    assert reloaded.auto_label is None


async def test_skips_alert_with_existing_auto_label(
    labeler: AutoLabeler,
    store: AlertStore,
) -> None:
    alert = _alert(minutes_ago=10, auto_label="false")
    await store.write(alert)
    written = await labeler.label_unlabeled()
    assert written == 0


async def test_only_errors_count_not_warnings(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
) -> None:
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    # 10 WARN entries — should not push us over threshold.
    for i in range(10):
        await _push_error(redis, base_ms + (i + 1) * 1000, level="WARN")
    await labeler.label_unlabeled()
    reloaded = await store.read(alert.id)
    assert reloaded is not None
    assert reloaded.auto_label == "false"


async def test_only_window_errors_count(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
) -> None:
    """Errors before the alert or > window_sec after must be ignored."""
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    # Stream IDs must be strictly increasing → push in chronological order.
    for ms in sorted(base_ms - (i + 1) * 1000 for i in range(20)):
        await _push_error(redis, ms)
    for i in range(20):
        await _push_error(redis, base_ms + (40 * 60 + i) * 1000)
    await labeler.label_unlabeled()
    reloaded = await store.read(alert.id)
    assert reloaded is not None
    assert reloaded.auto_label == "false"


async def test_writes_to_cold_tier_only_alert(
    labeler: AutoLabeler,
    redis: RedisClient,
    archive: SqliteArchive,
) -> None:
    alert = _alert(minutes_ago=10)
    await archive.insert(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    for i in range(10):
        await _push_error(redis, base_ms + (i + 1) * 1000)
    written = await labeler.label_unlabeled()
    assert written == 1
    reloaded = await archive.get(str(alert.id))
    assert reloaded is not None
    assert reloaded.auto_label == "real"


async def test_excludes_alerts_older_than_lookback(
    labeler: AutoLabeler,
    archive: SqliteArchive,
) -> None:
    old = _alert(minutes_ago=60 * 24 * 60)  # 60 days
    await archive.insert(old)
    written = await labeler.label_unlabeled()
    assert written == 0


async def test_dedupes_alert_present_in_both_tiers(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    await archive.insert(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    for i in range(10):
        await _push_error(redis, base_ms + (i + 1) * 1000)
    written = await labeler.label_unlabeled()
    # Only one logical alert → only one write.
    assert written == 1


async def test_idempotent_when_run_twice(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
) -> None:
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    for i in range(10):
        await _push_error(redis, base_ms + (i + 1) * 1000)
    assert await labeler.label_unlabeled() == 1
    # Second pass — already labeled, so no work.
    assert await labeler.label_unlabeled() == 0


async def test_threshold_boundary_strictly_greater_than(
    labeler: AutoLabeler,
    redis: RedisClient,
    store: AlertStore,
) -> None:
    """Spec: 'auto_label real if > T, else false' — equality is 'false'."""
    alert = _alert(minutes_ago=10)
    await store.write(alert)
    base_ms = int(alert.timestamp.timestamp() * 1000)
    # Exactly 5 errors (threshold) — should be 'false' (not strictly greater).
    for i in range(5):
        await _push_error(redis, base_ms + (i + 1) * 1000)
    await labeler.label_unlabeled()
    reloaded = await store.read(alert.id)
    assert reloaded is not None
    assert reloaded.auto_label == "false"
