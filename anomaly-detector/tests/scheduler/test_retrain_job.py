"""Tests for the retrain orchestrator (T7.5)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.vocab import Vocab

from app.alerting.dedup import AlertCooldown
from app.alerting.email_alerting import EmailAlerter
from app.detection.alert import Alert
from app.detection.statistical_fallback import StatisticalFallback
from app.models.fine_tuner import FineTuneMetrics, FineTuner
from app.models.predictor import Predictor
from app.models.versioning import LATEST_FILE, ModelVersionStore
from app.parser.log_router import RAW_STREAM
from app.scheduler.retrain_job import RetrainOrchestrator
from app.scheduler.retrain_log import RetrainLogWriter, RetrainOutcome
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def _push_raw_logs(redis: RedisClient, count: int) -> None:
    base = datetime.now(tz=UTC) - timedelta(hours=1)
    fake = redis._client
    assert fake is not None
    for i in range(count):
        ts = base + timedelta(seconds=i)
        ts_ms = int(ts.timestamp() * 1000)
        fields = {
            "request_id": "rq",
            "timestamp": ts.isoformat(),
            "level": "INFO",
            "service": "svc",
            "message": f"msg {i}",
            "user_id": "",
            "session_id": "",
            "event_name": "",
            "metadata": orjson.dumps({}).decode(),
        }
        await fake.xadd(RAW_STREAM, fields, id=f"{ts_ms}-0")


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
    monkeypatch.setenv("LOG_WINDOW_SIZE", "3")
    monkeypatch.setenv("RETRAIN_EPOCHS", "2")
    monkeypatch.setenv("FINE_TUNER_MIN_SAMPLES", "5")
    monkeypatch.setenv("THRESHOLD_TUNER_MIN_PER_LABEL", "3")
    monkeypatch.setenv("AUTO_LABEL_ERROR_THRESHOLD", "5")


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    return d


@pytest.fixture
async def predictor(model_dir: Path) -> Predictor:
    base = HybridAnomalyModel(input_dim=5)
    torch.save(base.state_dict(), model_dir / "model_seed.pt")
    (model_dir / LATEST_FILE).write_text("model_seed.pt", encoding="utf-8")
    store = ModelVersionStore(model_dir)
    p = Predictor(store, StatisticalFallback())
    await p.load()
    return p


@pytest.fixture
def version_store(model_dir: Path) -> ModelVersionStore:
    return ModelVersionStore(model_dir)


@pytest.fixture
def vocab() -> Vocab:
    return Vocab()


@pytest.fixture
def drain3(tmp_path: Path, vocab: Vocab) -> Drain3Parser:
    return Drain3Parser(tmp_path / "drain3.bin", vocab)


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


@pytest.fixture
def store(fake_redis: FakeRedis, archive: SqliteArchive) -> AlertStore:
    return AlertStore(_wrap(fake_redis), archive)


@pytest.fixture
def log_writer(tmp_path: Path) -> RetrainLogWriter:
    return RetrainLogWriter(tmp_path / "hist" / "retrain_log.json")


@pytest.fixture
def email_alerter(fake_redis: FakeRedis) -> EmailAlerter:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=600)
    return EmailAlerter(get_settings(), cooldown)


@pytest.fixture
def orchestrator(  # noqa: PLR0913
    fake_redis: FakeRedis,
    predictor: Predictor,
    store: AlertStore,
    archive: SqliteArchive,
    version_store: ModelVersionStore,
    vocab: Vocab,
    drain3: Drain3Parser,
    email_alerter: EmailAlerter,
    log_writer: RetrainLogWriter,
) -> RetrainOrchestrator:
    from app.config import get_settings

    settings = get_settings()
    redis = _wrap(fake_redis)
    fine_tuner = FineTuner(
        predictor=predictor,
        redis=redis,
        vocab=vocab,
        parser=drain3,
        settings=settings,
        lookback_hours=24,
        max_samples=50,
    )
    return RetrainOrchestrator(
        predictor=predictor,
        redis=redis,
        store=store,
        archive=archive,
        version_store=version_store,
        vocab=vocab,
        parser=drain3,
        email_alerter=email_alerter,
        log_writer=log_writer,
        settings=settings,
        fine_tuner=fine_tuner,
    )


async def test_skips_when_fine_tuner_skips(
    orchestrator: RetrainOrchestrator,
    log_writer: RetrainLogWriter,
) -> None:
    """No training data → fine-tuner reports insufficient → outcome=SKIPPED."""
    entry = await orchestrator.run()
    assert entry.outcome == RetrainOutcome.SKIPPED_INSUFFICIENT_DATA
    assert entry.model_version is None
    persisted = await log_writer.read_all()
    assert len(persisted) == 1
    assert persisted[0].outcome == RetrainOutcome.SKIPPED_INSUFFICIENT_DATA


async def test_skips_when_no_far_improvement(
    orchestrator: RetrainOrchestrator,
) -> None:
    """If FAR_after >= FAR_before, no swap should happen."""
    orchestrator._fine_tuner = MagicMock()  # type: ignore[assignment]
    orchestrator._fine_tuner.fine_tune = AsyncMock(
        return_value=(
            {"key": torch.zeros(1)},
            FineTuneMetrics(
                samples_used=100,
                val_samples=20,
                epochs_run=2,
                training_duration_sec=1.5,
                final_loss=0.1,
                far_before=0.2,
                far_after=0.25,
                skipped=False,
            ),
        ),
    )
    entry = await orchestrator.run()
    assert entry.outcome == RetrainOutcome.SKIPPED_NO_IMPROVEMENT
    assert entry.model_version is None


async def test_swaps_when_far_improves(
    orchestrator: RetrainOrchestrator,
    predictor: Predictor,
    model_dir: Path,
) -> None:
    """A real candidate state_dict + far_after < far_before triggers swap."""
    real_state = HybridAnomalyModel(input_dim=5).state_dict()
    orchestrator._fine_tuner = MagicMock()  # type: ignore[assignment]
    orchestrator._fine_tuner.fine_tune = AsyncMock(
        return_value=(
            real_state,
            FineTuneMetrics(
                samples_used=100,
                val_samples=20,
                epochs_run=2,
                training_duration_sec=1.5,
                final_loss=0.1,
                far_before=0.30,
                far_after=0.15,
                skipped=False,
            ),
        ),
    )
    entry = await orchestrator.run()
    assert entry.outcome == RetrainOutcome.SUCCESS
    assert entry.model_version is not None
    assert (model_dir / entry.model_version).exists()
    assert predictor.version == entry.model_version


async def test_failure_writes_log_entry_and_calls_email(
    orchestrator: RetrainOrchestrator,
    log_writer: RetrainLogWriter,
) -> None:
    """Any exception inside the locked region surfaces as outcome=FAILED."""
    boom = RuntimeError("synthetic boom")
    orchestrator._auto_labeler = MagicMock()  # type: ignore[assignment]
    orchestrator._auto_labeler.label_unlabeled = AsyncMock(side_effect=boom)
    sent: list[Alert] = []

    async def _capture(alert: Alert) -> object:
        sent.append(alert)
        return "sent"

    orchestrator._email_alerter = MagicMock()  # type: ignore[assignment]
    orchestrator._email_alerter.send = AsyncMock(side_effect=_capture)

    entry = await orchestrator.run()
    assert entry.outcome == RetrainOutcome.FAILED
    assert entry.error is not None
    assert "synthetic boom" in entry.error
    persisted = await log_writer.read_all()
    assert len(persisted) == 1
    assert persisted[0].outcome == RetrainOutcome.FAILED
    # admin email attempted
    assert len(sent) == 1
    assert sent[0].service == "retrain-job"
    assert sent[0].severity == "HIGH"


async def test_log_entry_records_threshold_before_and_after(
    orchestrator: RetrainOrchestrator,
) -> None:
    entry = await orchestrator.run()
    assert 0.0 <= entry.threshold_before <= 1.0
    assert 0.0 <= entry.threshold_after <= 1.0


async def test_counts_human_labels_in_lookback(
    orchestrator: RetrainOrchestrator,
    archive: SqliteArchive,
) -> None:
    # 3 human-labeled alerts in last 30 days.
    for label in ("real", "false", "real"):
        a = Alert(
            timestamp=datetime.now(tz=UTC) - timedelta(minutes=5),
            type="log",
            service="x",
            score=0.95,
            severity="HIGH",
            description="x",
        )
        a.label = label  # type: ignore[assignment]
        await archive.insert(a)
    entry = await orchestrator.run()
    assert entry.human_labels_used == 3


async def test_concurrent_runs_serialize(
    orchestrator: RetrainOrchestrator,
) -> None:
    """The module-level _RUN_LOCK must serialize two concurrent invocations."""
    started: list[float] = []
    finished: list[float] = []
    real_fine_tune = orchestrator._fine_tuner.fine_tune

    async def _slow(*args: object, **kwargs: object) -> tuple[None, FineTuneMetrics]:
        started.append(asyncio.get_event_loop().time())
        await asyncio.sleep(0.05)
        finished.append(asyncio.get_event_loop().time())
        return await real_fine_tune(*args, **kwargs)  # type: ignore[arg-type]

    orchestrator._fine_tuner.fine_tune = _slow  # type: ignore[assignment]
    await asyncio.gather(orchestrator.run(), orchestrator.run())
    # If serialized: first finished before second started.
    assert started[1] >= finished[0]


async def test_persisted_threshold_used_as_before(
    orchestrator: RetrainOrchestrator,
    fake_redis: FakeRedis,
) -> None:
    """ThresholdTuner.load_persisted is honored — threshold_before should
    reflect the previously-persisted value."""
    from app.scheduler.threshold_tuner import THRESHOLD_TUNER_KEY

    await fake_redis.set(THRESHOLD_TUNER_KEY, b"0.77")
    entry = await orchestrator.run()
    assert entry.threshold_before == pytest.approx(0.77)


async def test_run_uses_supplied_now(
    orchestrator: RetrainOrchestrator,
) -> None:
    fixed = datetime(2026, 5, 19, 2, 0, tzinfo=UTC)
    entry = await orchestrator.run(now=fixed)
    assert entry.date == fixed


async def test_auto_labels_count_returned_in_entry(
    orchestrator: RetrainOrchestrator,
    archive: SqliteArchive,
    fake_redis: FakeRedis,
) -> None:
    """An unlabeled alert gets auto-labeled during run; the count surfaces."""
    a = Alert(
        timestamp=datetime.now(tz=UTC) - timedelta(minutes=5),
        type="log",
        service="x",
        score=0.95,
        severity="HIGH",
        description="x",
    )
    await archive.insert(a)
    entry = await orchestrator.run()
    assert entry.auto_labels_used == 1
    # And the alert now has auto_label set.
    reloaded = await archive.get(str(a.id))
    assert reloaded is not None
    assert reloaded.auto_label is not None
    _ = fake_redis  # implicitly referenced via the fixture chain
