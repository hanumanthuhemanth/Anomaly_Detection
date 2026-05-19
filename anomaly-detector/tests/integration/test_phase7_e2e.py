"""Phase 7 end-to-end: seed Redis + archive; trigger retrain; verify side effects.

Spins up the full app via ``app.router.lifespan_context(app)`` so the
APScheduler + all background tasks are wired exactly as in production.
We then drive the orchestrator manually (via ``trigger_now()``) rather
than waiting for the cron, but the orchestrator instance is the same
one APScheduler holds — proving the bind is correct.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import orjson
import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel

from app.detection.alert import Alert
from app.models.versioning import LATEST_FILE
from app.parser.log_router import RAW_STREAM, SYSTEM_STREAM
from app.scheduler.retrain_log import RetrainLogWriter, RetrainOutcome
from app.scheduler.threshold_tuner import THRESHOLD_TUNER_KEY

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fakeredis.aioredis import FakeRedis
    from fastapi import FastAPI


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "phase7-key")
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
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("LOG_WINDOW_SIZE", "3")
    monkeypatch.setenv("RETRAIN_EPOCHS", "2")
    monkeypatch.setenv("FINE_TUNER_MIN_SAMPLES", "5")
    monkeypatch.setenv("THRESHOLD_TUNER_MIN_PER_LABEL", "3")
    monkeypatch.setenv("AUTO_LABEL_ERROR_THRESHOLD", "3")
    # Seed a base model so Predictor.load picks it up.
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    base = HybridAnomalyModel(input_dim=5)
    torch.save(base.state_dict(), tmp_path / "models" / "model_seed.pt")
    (tmp_path / "models" / LATEST_FILE).write_text("model_seed.pt", encoding="utf-8")


@pytest.fixture
async def app_running(fake_redis: FakeRedis) -> AsyncIterator[FastAPI]:
    from app.main import create_app
    from app.storage.redis_client import RedisClient

    async def _fake_connect(self: RedisClient) -> None:
        self._client = fake_redis

    with (
        patch.object(RedisClient, "connect", autospec=True, side_effect=_fake_connect),
        patch("app.alerting.email_alerting.aiosmtplib.send", new=AsyncMock()),
    ):
        app = create_app()
        async with app.router.lifespan_context(app):
            yield app


async def _seed_raw_logs(fake: FakeRedis, count: int) -> None:
    """Populate raw-logs with ``count`` INFO entries; the fine-tuner reads these."""
    base = datetime.now(tz=UTC) - timedelta(hours=2)
    for i in range(count):
        ts = base + timedelta(seconds=i)
        ts_ms = int(ts.timestamp() * 1000)
        fields = {
            "request_id": "rq",
            "timestamp": ts.isoformat(),
            "level": "INFO",
            "service": "svc",
            "message": f"message {i}",
            "user_id": "",
            "session_id": "",
            "event_name": "",
            "metadata": orjson.dumps({}).decode(),
        }
        await fake.xadd(RAW_STREAM, fields, id=f"{ts_ms}-0")


async def _seed_system_errors(fake: FakeRedis, alert_ts: datetime, count: int) -> None:
    """Push ``count`` ERROR entries into stream:system-logs RIGHT AFTER alert_ts."""
    base_ms = int(alert_ts.timestamp() * 1000)
    for i in range(count):
        ms = base_ms + (i + 1) * 1000
        await fake.xadd(
            SYSTEM_STREAM,
            {"level": "ERROR", "service": "svc"},
            id=f"{ms}-0",
        )


async def _seed_alerts(app: FastAPI, labeled_real: int, labeled_false: int, unlabeled: int) -> None:
    """Insert labeled + unlabeled alerts into the archive so tuner/labeler have data."""
    archive = app.state.alert_archive
    # 4h in the past so the post-alert error windows still fall in the past.
    base = datetime.now(tz=UTC) - timedelta(hours=4)
    for i in range(labeled_real):
        a = Alert(
            timestamp=base + timedelta(seconds=i),
            type="log",
            service="svc",
            score=0.90 + i * 0.001,
            severity="HIGH",
            description="x",
        )
        a.label = "real"
        await archive.insert(a)
    for i in range(labeled_false):
        a = Alert(
            timestamp=base + timedelta(seconds=100 + i),
            type="log",
            service="svc",
            score=0.62 + i * 0.001,
            severity="LOW",
            description="x",
        )
        a.label = "false"
        await archive.insert(a)
    for i in range(unlabeled):
        # 1h apart so each alert's 30-min post-error window is disjoint;
        # keeps stream IDs strictly increasing when we seed them.
        a = Alert(
            timestamp=base + timedelta(seconds=3000 + i * 3600),
            type="log",
            service="svc",
            score=0.95,
            severity="HIGH",
            description="x",
        )
        await archive.insert(a)


async def test_retrain_pipeline_end_to_end(
    app_running: FastAPI,
    fake_redis: FakeRedis,
) -> None:
    """Seed everything, trigger retrain manually, assert the side effects."""
    # 1. Raw logs → training data
    await _seed_raw_logs(fake_redis, count=30)

    # 2. Labeled alerts → threshold tuner has signal
    await _seed_alerts(app_running, labeled_real=4, labeled_false=4, unlabeled=2)

    # 3. ERRORs after each unlabeled alert → auto-labeler will tag them
    # (the unlabeled alerts were seeded above starting at base + 200s).
    archive = app_running.state.alert_archive
    items, _ = await archive.query(limit=100)
    unlabeled = sorted(
        (a for a in items if a.label is None and a.auto_label is None),
        key=lambda a: a.timestamp,
    )
    assert len(unlabeled) == 2
    # Stream IDs must be strictly increasing → seed errors in alert-time order.
    for alert in unlabeled:
        await _seed_system_errors(fake_redis, alert.timestamp, count=10)

    # 4. Capture pre-state.
    version_store = app_running.state.version_store
    prev_versions = {v.name for v in version_store.list_versions()}
    orchestrator = app_running.state.retrain_orchestrator
    scheduler = app_running.state.retrain_scheduler
    assert scheduler.is_running is True

    # 5. Trigger manually (this is the same orchestrator instance APScheduler holds).
    entry = await orchestrator.run()

    # 6. Outcome must be one of the success / skip variants — never failed.
    assert entry.outcome != RetrainOutcome.FAILED

    # 7. Auto-labels written for the unlabeled alerts.
    assert entry.auto_labels_used == 2

    # 8. Human labels counted.
    assert entry.human_labels_used == 8

    # 9. Retrain log persisted with our entry.
    from app.config import get_settings

    settings = get_settings()
    log_writer = RetrainLogWriter(settings.history_dir / "retrain_log.json")
    persisted = await log_writer.read_all()
    assert len(persisted) == 1
    assert persisted[0].outcome == entry.outcome

    # 10. Threshold tuner committed a value to Redis.
    raw = await fake_redis.get(THRESHOLD_TUNER_KEY)
    assert raw is not None
    assert 0.5 <= float(raw) <= 0.95

    # 11. If outcome is SUCCESS, a new .pt + latest.txt pointer exist.
    if entry.outcome == RetrainOutcome.SUCCESS:
        assert entry.model_version is not None
        new_versions = {v.name for v in version_store.list_versions()}
        assert entry.model_version in new_versions - prev_versions
        latest = (settings.model_dir / LATEST_FILE).read_text(encoding="utf-8").strip()
        assert latest == entry.model_version
        # And the live predictor is using it.
        assert app_running.state.predictor.version == entry.model_version


async def test_retrain_with_insufficient_training_data_skips_cleanly(
    app_running: FastAPI,
    fake_redis: FakeRedis,
) -> None:
    """Tiny raw-logs set → fine-tuner skips, orchestrator still completes."""
    # Only 3 entries — far below FINE_TUNER_MIN_SAMPLES=5.
    await _seed_raw_logs(fake_redis, count=3)
    orchestrator = app_running.state.retrain_orchestrator
    entry = await orchestrator.run()
    assert entry.outcome == RetrainOutcome.SKIPPED_INSUFFICIENT_DATA
    assert entry.model_version is None
    # Log still gets the entry.
    from app.config import get_settings

    log_writer = RetrainLogWriter(get_settings().history_dir / "retrain_log.json")
    assert len(await log_writer.read_all()) == 1


async def test_scheduler_holds_same_orchestrator_instance(
    app_running: FastAPI,
) -> None:
    """Sanity: the APScheduler's scheduled callback targets the orchestrator
    we expose on app.state, not a separate copy."""
    sched = app_running.state.retrain_scheduler
    # The wrapper's internal handle points at the same orchestrator.
    assert sched._orchestrator is app_running.state.retrain_orchestrator
