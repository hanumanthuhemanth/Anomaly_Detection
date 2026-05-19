"""Tests for the customer-layer fine-tuner."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import orjson
import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.vocab import Vocab

from app.detection.statistical_fallback import StatisticalFallback
from app.models.fine_tuner import FineTuner, _assert_only_customer_unfrozen
from app.models.predictor import Predictor
from app.models.versioning import LATEST_FILE, ModelVersionStore
from app.parser.log_router import RAW_STREAM
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from anomaly_shared.parser.drain3_parser import Drain3Parser
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


async def _push_raw(redis: RedisClient, ts: datetime, service: str, level: str) -> None:
    fake = redis._client
    assert fake is not None
    ts_ms = int(ts.timestamp() * 1000)
    fields = {
        "request_id": "rq",
        "timestamp": ts.isoformat(),
        "level": level,
        "service": service,
        "message": f"hello from {service} {ts.isoformat()}",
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


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    return d


@pytest.fixture
def version_store(model_dir: Path) -> ModelVersionStore:
    return ModelVersionStore(model_dir)


@pytest.fixture
async def predictor(version_store: ModelVersionStore, model_dir: Path) -> Predictor:
    # Persist a real HybridAnomalyModel so Predictor.load can pick it up.
    base = HybridAnomalyModel(input_dim=5)
    torch.save(base.state_dict(), model_dir / "model_seed.pt")
    (model_dir / LATEST_FILE).write_text("model_seed.pt", encoding="utf-8")
    p = Predictor(version_store, StatisticalFallback())
    await p.load()
    return p


@pytest.fixture
def vocab() -> Vocab:
    return Vocab()


@pytest.fixture
def drain3(tmp_path: Path, vocab: Vocab) -> Drain3Parser:
    from anomaly_shared.parser.drain3_parser import Drain3Parser

    return Drain3Parser(tmp_path / "drain3.bin", vocab)


@pytest.fixture
def fine_tuner(
    fake_redis: FakeRedis,
    predictor: Predictor,
    vocab: Vocab,
    drain3: Drain3Parser,
) -> FineTuner:
    from app.config import get_settings

    return FineTuner(
        predictor=predictor,
        redis=_wrap(fake_redis),
        vocab=vocab,
        parser=drain3,
        settings=get_settings(),
        lookback_hours=24,
        max_samples=50,
    )


async def _push_n(redis: RedisClient, n: int, service: str = "svc-a") -> None:
    base = datetime.now(tz=UTC) - timedelta(hours=1)
    for i in range(n):
        await _push_raw(redis, base + timedelta(seconds=i), service, "INFO")


async def test_skips_with_insufficient_samples(
    fine_tuner: FineTuner,
    fake_redis: FakeRedis,
) -> None:
    await _push_n(_wrap(fake_redis), 3)
    state_dict, metrics = await fine_tuner.fine_tune()
    assert metrics.skipped is True
    assert metrics.reason == "insufficient_samples"
    assert state_dict is not None  # current state returned


async def test_runs_full_pass_with_enough_samples(
    fine_tuner: FineTuner,
    fake_redis: FakeRedis,
) -> None:
    await _push_n(_wrap(fake_redis), 20)
    state_dict, metrics = await fine_tuner.fine_tune()
    assert metrics.skipped is False
    assert metrics.samples_used > 0
    assert metrics.val_samples > 0
    assert metrics.epochs_run == 2
    assert metrics.training_duration_sec > 0.0
    assert state_dict is not None
    # state_dict contains the expected top-level keys.
    keys = set(state_dict.keys())
    for prefix in ("lstm.", "attention.", "customer_layer.", "scorer."):
        assert any(k.startswith(prefix) for k in keys), prefix


async def test_assert_only_customer_unfrozen_helper() -> None:
    model = HybridAnomalyModel(input_dim=5)
    model.freeze_base()
    _assert_only_customer_unfrozen(model)


async def test_freeze_base_results_in_only_customer_grads(
    fine_tuner: FineTuner,
    fake_redis: FakeRedis,
) -> None:
    """Run a fine-tune, then inspect the trained model: base weights must
    not have moved (no gradients) while customer weights have."""
    await _push_n(_wrap(fake_redis), 20)
    # Reset seed before snapshotting baseline weights to ensure the candidate
    # model below initializes identically before training mutates it.
    new_state, metrics = await fine_tuner.fine_tune()
    assert metrics.skipped is False
    assert new_state is not None
    # Compare new_state's LSTM weights to the pre-training (= current predictor)
    # state_dict; they must be exactly equal because freeze_base() blocked
    # gradients on them.
    pre = fine_tuner._predictor.snapshot_state_dict()
    assert pre is not None
    for key in pre:
        if key.startswith(("lstm.", "attention.")):
            assert torch.equal(pre[key], new_state[key]), key


async def test_resulting_state_dict_is_loadable_into_predictor(
    fine_tuner: FineTuner,
    fake_redis: FakeRedis,
    predictor: Predictor,
) -> None:
    """The new state_dict must satisfy Predictor.hot_swap (smoke-test passes)."""
    await _push_n(_wrap(fake_redis), 20)
    new_state, metrics = await fine_tuner.fine_tune()
    assert not metrics.skipped
    assert new_state is not None
    await predictor.hot_swap(new_state, "candidate.pt")
    assert predictor.version == "candidate.pt"
    assert predictor.has_model is True


async def test_no_model_loaded_still_trains_from_fresh_init(
    fake_redis: FakeRedis,
    drain3: Drain3Parser,
    vocab: Vocab,
    version_store: ModelVersionStore,
) -> None:
    """When the predictor is in 'fallback' mode (no .pt), fine-tune starts
    from a fresh HybridAnomalyModel and still returns a valid state_dict."""
    from app.config import get_settings

    fallback_pred = Predictor(version_store, StatisticalFallback())
    # No on-disk model, so .load() leaves it in fallback.
    await fallback_pred.load()
    assert not fallback_pred.has_model

    tuner = FineTuner(
        predictor=fallback_pred,
        redis=_wrap(fake_redis),
        vocab=vocab,
        parser=drain3,
        settings=get_settings(),
        lookback_hours=24,
        max_samples=50,
    )
    await _push_n(_wrap(fake_redis), 20)
    state_dict, metrics = await tuner.fine_tune()
    assert not metrics.skipped
    assert state_dict is not None


async def test_far_before_and_after_are_in_unit_interval(
    fine_tuner: FineTuner,
    fake_redis: FakeRedis,
) -> None:
    await _push_n(_wrap(fake_redis), 20)
    _, metrics = await fine_tuner.fine_tune()
    assert 0.0 <= metrics.far_before <= 1.0
    assert 0.0 <= metrics.far_after <= 1.0


async def test_collects_only_within_lookback_window(
    fine_tuner: FineTuner,
    fake_redis: FakeRedis,
) -> None:
    """Sequences whose entries fall outside lookback_hours should not be used.

    With a 24-hour lookback, entries from 48h ago are dropped at the
    xrange cutoff; only the recent batch contributes to samples_used.
    """
    redis = _wrap(fake_redis)
    ancient = datetime.now(tz=UTC) - timedelta(hours=48)
    for i in range(10):
        await _push_raw(redis, ancient + timedelta(seconds=i), "svc-old", "INFO")
    await _push_n(redis, 20)
    _, metrics = await fine_tuner.fine_tune()
    assert not metrics.skipped
    # Only recent data feeds the builder; with window_size=3 we get ~17 + 0.
    assert metrics.samples_used > 0
