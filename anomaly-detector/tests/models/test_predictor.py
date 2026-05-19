"""Tests for the Predictor — load, hot_swap, score, fallback, timeout."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.feature_engine import FEAT_DIM

from app.detection.statistical_fallback import StatisticalFallback
from app.models.predictor import FALLBACK_VERSION, Predictor
from app.models.versioning import ModelVersionStore

# ─── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def store(tmp_path: Path) -> ModelVersionStore:
    return ModelVersionStore(tmp_path / "models")


@pytest.fixture
def fallback() -> StatisticalFallback:
    return StatisticalFallback()


@pytest.fixture
def predictor(store: ModelVersionStore, fallback: StatisticalFallback) -> Predictor:
    return Predictor(store, fallback, device="cpu", input_dim=FEAT_DIM)


def _trained_state_dict() -> dict[str, torch.Tensor]:
    """Build a small but architecturally-correct state_dict for the predictor."""
    model = HybridAnomalyModel(input_dim=FEAT_DIM)
    return {k: v.clone() for k, v in model.state_dict().items()}


# ─── load() ────────────────────────────────────────────────────────────────────


async def test_load_falls_back_when_no_model_present(predictor: Predictor) -> None:
    await predictor.load()
    assert predictor.version == FALLBACK_VERSION
    assert not predictor.has_model


async def test_load_succeeds_with_saved_model(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    name = await store.save(_trained_state_dict(), label="initial")
    await predictor.load()
    assert predictor.has_model
    assert predictor.version == name


async def test_load_falls_back_on_state_dict_shape_mismatch(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    # Save a state_dict with the wrong input_dim — predictor builds with FEAT_DIM
    # and must refuse the mismatched dict, staying in fallback.
    bad_model = HybridAnomalyModel(input_dim=FEAT_DIM + 7)
    await store.save({k: v.clone() for k, v in bad_model.state_dict().items()}, label="mismatch")
    await predictor.load()
    assert predictor.version == FALLBACK_VERSION
    assert not predictor.has_model


# ─── score() — fallback path ───────────────────────────────────────────────────


async def test_score_in_fallback_returns_zero_for_empty_tensor(predictor: Predictor) -> None:
    await predictor.load()
    out = await predictor.score(torch.zeros(0), fallback_metric="log:svc")
    assert out == 0.0


async def test_score_in_fallback_returns_finite_value(predictor: Predictor) -> None:
    await predictor.load()
    x = torch.randn(20, FEAT_DIM)
    out = await predictor.score(x, fallback_metric="log:test")
    assert 0.0 <= out <= 1.0


async def test_score_in_fallback_handles_nan_input(predictor: Predictor) -> None:
    await predictor.load()
    x = torch.full((20, FEAT_DIM), float("nan"))
    out = await predictor.score(x, fallback_metric="log:nan")
    assert 0.0 <= out <= 1.0


# ─── score() — model loaded ────────────────────────────────────────────────────


async def test_score_with_loaded_model_returns_clamped(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    await store.save(_trained_state_dict(), label="ok")
    await predictor.load()
    x = torch.zeros(20, FEAT_DIM)
    out = await predictor.score(x)
    assert 0.0 <= out <= 1.0


async def test_score_falls_back_on_inference_timeout(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    await store.save(_trained_state_dict(), label="ok2")
    await predictor.load()
    # Patch the worker-thread infer to "hang" so wait_for trips its timeout.
    import asyncio

    async def _hang(_x: torch.Tensor) -> float:
        await asyncio.sleep(10)
        return 0.5

    with patch.object(predictor, "_score_with_model", side_effect=_hang), patch(
        "app.models.predictor.INFERENCE_TIMEOUT_SEC",
        0.05,
    ):
        out = await predictor.score(torch.zeros(20, FEAT_DIM), fallback_metric="log:timeout")
    assert 0.0 <= out <= 1.0  # fell back, still a valid score


async def test_sync_infer_clamps_out_of_range_score(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    await store.save(_trained_state_dict(), label="ok3")
    await predictor.load()
    # Patch the model's forward to return an out-of-range value; predictor clamps.
    assert predictor._model is not None

    def _bad_forward(_x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([[2.5]])  # > 1.0

    with patch.object(predictor._model, "__call__", side_effect=_bad_forward):
        score = predictor._sync_infer(torch.zeros(1, 20, FEAT_DIM))
    assert 0.0 <= score <= 1.0


# ─── hot_swap() ────────────────────────────────────────────────────────────────


async def test_hot_swap_replaces_model(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    await store.save(_trained_state_dict(), label="initial")
    await predictor.load()
    initial_version = predictor.version

    fresh = _trained_state_dict()
    await predictor.hot_swap(fresh, "v2-rollback")
    assert predictor.version == "v2-rollback"
    assert predictor.version != initial_version
    assert predictor.has_model


async def test_hot_swap_rejects_shape_mismatch(predictor: Predictor) -> None:
    bad = HybridAnomalyModel(input_dim=FEAT_DIM + 3).state_dict()
    with pytest.raises((RuntimeError, ValueError)):
        await predictor.hot_swap(bad, "broken")


# ─── snapshot_state_dict() ─────────────────────────────────────────────────────


async def test_snapshot_returns_none_in_fallback(predictor: Predictor) -> None:
    await predictor.load()
    assert predictor.snapshot_state_dict() is None


async def test_snapshot_returns_cpu_clone_of_state_dict(
    predictor: Predictor,
    store: ModelVersionStore,
) -> None:
    await store.save(_trained_state_dict(), label="snap")
    await predictor.load()
    snap = predictor.snapshot_state_dict()
    assert snap is not None
    # All tensors must be CPU.
    assert all(t.device.type == "cpu" for t in snap.values())
    # Must be a clone, not an alias of the live state_dict.
    live = predictor._model.state_dict()  # type: ignore[union-attr]
    a_key = next(iter(live.keys()))
    # Mutating the snapshot should not bleed into the live model.
    snap[a_key].fill_(999.0)
    assert not torch.equal(snap[a_key], live[a_key])


# ─── properties ────────────────────────────────────────────────────────────────


def test_properties_are_consistent_with_init(predictor: Predictor) -> None:
    assert predictor.device.type == "cpu"
    assert predictor.input_dim == FEAT_DIM
    assert predictor.version == FALLBACK_VERSION
    assert not predictor.has_model
