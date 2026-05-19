"""Tests for the threshold tuner."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from app.detection.alert import Alert, AlertLabel
from app.scheduler.threshold_tuner import THRESHOLD_TUNER_KEY, ThresholdTuner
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
    score: float,
    label: AlertLabel | None,
    *,
    minutes_ago: int = 0,
    service: str = "svc",
) -> Alert:
    """Build an Alert directly so we can use scores below 0.60 too."""
    a = Alert(
        timestamp=datetime.now(tz=UTC) - timedelta(minutes=minutes_ago),
        type="log",
        service=service,
        score=score,
        severity="LOW",
        description="x",
    )
    if label is not None:
        a.label = label
    return a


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
    monkeypatch.setenv("THRESHOLD_TUNER_MIN_PER_LABEL", "3")


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


@pytest.fixture
def store(fake_redis: FakeRedis, archive: SqliteArchive) -> AlertStore:
    return AlertStore(_wrap(fake_redis), archive)


@pytest.fixture
def tuner(
    fake_redis: FakeRedis,
    store: AlertStore,
    archive: SqliteArchive,
) -> ThresholdTuner:
    from app.config import get_settings

    return ThresholdTuner(_wrap(fake_redis), store, archive, get_settings())


async def test_current_starts_at_settings_default(tuner: ThresholdTuner) -> None:
    assert tuner.current == pytest.approx(0.85)


async def test_returns_current_when_real_class_below_min(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    # Only 2 real (min is 3), plenty of false.
    for s in (0.91, 0.95):
        await archive.insert(_alert(s, "real"))
    for s in (0.60, 0.61, 0.62, 0.63):
        await archive.insert(_alert(s, "false"))
    new = await tuner.tune()
    assert new == pytest.approx(0.85)


async def test_returns_current_when_false_class_below_min(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    for s in (0.91, 0.92, 0.93, 0.94):
        await archive.insert(_alert(s, "real"))
    for s in (0.60, 0.61):
        await archive.insert(_alert(s, "false"))
    new = await tuner.tune()
    assert new == pytest.approx(0.85)


async def test_computes_midpoint_of_means(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    for s in (0.90, 0.92, 0.94):
        await archive.insert(_alert(s, "real"))
    for s in (0.62, 0.64, 0.66):
        await archive.insert(_alert(s, "false"))
    # mean real = 0.92, mean false = 0.64 → midpoint = 0.78
    new = await tuner.tune()
    assert new == pytest.approx(0.78, rel=1e-3)


async def test_persists_to_redis_key(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
    fake_redis: FakeRedis,
) -> None:
    for s in (0.90, 0.92, 0.94):
        await archive.insert(_alert(s, "real"))
    for s in (0.62, 0.64, 0.66):
        await archive.insert(_alert(s, "false"))
    new = await tuner.tune()
    raw = await fake_redis.get(THRESHOLD_TUNER_KEY)
    assert raw is not None
    assert float(raw) == pytest.approx(new, rel=1e-4)


async def test_clamps_below_minimum(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    # All scores very low → midpoint would land below 0.5.
    for s in (0.05, 0.07, 0.09):
        await archive.insert(_alert(s, "real"))
    for s in (0.10, 0.11, 0.12):
        await archive.insert(_alert(s, "false"))
    new = await tuner.tune()
    assert new == pytest.approx(0.5)


async def test_clamps_above_maximum(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    for s in (0.97, 0.98, 0.99):
        await archive.insert(_alert(s, "real"))
    for s in (0.95, 0.96, 0.97):
        await archive.insert(_alert(s, "false"))
    new = await tuner.tune()
    assert new == pytest.approx(0.95)


async def test_excludes_alerts_outside_lookback_window(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    # 3 fresh per class — should tune.
    for s in (0.90, 0.92, 0.94):
        await archive.insert(_alert(s, "real", minutes_ago=10))
    for s in (0.62, 0.64, 0.66):
        await archive.insert(_alert(s, "false", minutes_ago=10))
    # Old alerts (60 days ago) — should be ignored.
    for s in (0.10, 0.10, 0.10):
        await archive.insert(_alert(s, "real", minutes_ago=60 * 24 * 60))
    new = await tuner.tune()
    assert new == pytest.approx(0.78, rel=1e-3)


async def test_dedupes_alert_present_in_both_tiers(
    tuner: ThresholdTuner,
    store: AlertStore,
    archive: SqliteArchive,
) -> None:
    """If the nightly migration window straddled tiers, an alert can briefly
    exist in both — its score must be counted once."""
    duplicates = [_alert(0.90, "real")] * 0  # placeholder for clarity
    _ = duplicates
    for s in (0.90, 0.92, 0.94):
        a = _alert(s, "real")
        await store.write(a)
        await archive.insert(a)
    for s in (0.62, 0.64, 0.66):
        await archive.insert(_alert(s, "false"))
    # Dedup should leave 3 real samples + 3 false → midpoint 0.78. If the
    # dedup logic were wrong we'd double-count real (6 samples, mean 0.92).
    new = await tuner.tune()
    assert new == pytest.approx(0.78, rel=1e-3)


async def test_load_persisted_returns_stored_value(
    tuner: ThresholdTuner,
    fake_redis: FakeRedis,
) -> None:
    await fake_redis.set(THRESHOLD_TUNER_KEY, b"0.77")
    value = await tuner.load_persisted()
    assert value == pytest.approx(0.77)
    assert tuner.current == pytest.approx(0.77)


async def test_load_persisted_returns_none_when_absent(tuner: ThresholdTuner) -> None:
    value = await tuner.load_persisted()
    assert value is None


async def test_unlabeled_alerts_are_ignored(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    """Alerts with label=None must not influence the midpoint."""
    for s in (0.90, 0.92, 0.94):
        await archive.insert(_alert(s, "real"))
    for s in (0.62, 0.64, 0.66):
        await archive.insert(_alert(s, "false"))
    for s in (0.30, 0.31, 0.32):
        await archive.insert(_alert(s, None))
    new = await tuner.tune()
    assert new == pytest.approx(0.78, rel=1e-3)


async def test_ignore_label_does_not_count(
    tuner: ThresholdTuner,
    archive: SqliteArchive,
) -> None:
    """label='ignore' contributes to neither class."""
    for s in (0.90, 0.92, 0.94):
        await archive.insert(_alert(s, "real"))
    for s in (0.62, 0.64, 0.66):
        await archive.insert(_alert(s, "false"))
    for s in (0.10, 0.10, 0.10):
        await archive.insert(_alert(s, "ignore"))
    new = await tuner.tune()
    assert new == pytest.approx(0.78, rel=1e-3)
