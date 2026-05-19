"""Tests for the funnel-anomaly trainer.

Coverage: train_funnel_model happy path, no-funnel-data error, too-few-buckets
error, empty funnel_events validation, divergence on NaN loss.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.schemas.log_event import LogEvent

from src.baseline_computer import InMemoryBaselineStore
from src.funnel_trainer import (
    WINDOW_MINUTES,
    NoFunnelEventsError,
    _build_funnel_vectors,
    train_funnel_model,
)
from src.log_trainer import TrainingDivergedError, TrainMetrics

FUNNEL_EVENTS = ["page_view", "add_to_cart", "purchase"]


# ─── helpers ───────────────────────────────────────────────────────────────────


def _funnel_event(ts: datetime, name: str) -> LogEvent:
    return LogEvent(
        timestamp=ts,
        level="INFO",
        service="frontend",
        message=f"funnel:{name}",
        event_name=name,
    )


def _generate_funnel_stream(minutes: int, events_per_minute: int = 5) -> list[LogEvent]:
    """Produce a steady-state funnel event stream long enough to form windows."""
    base = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    rotation = ["page_view", "add_to_cart", "purchase"]
    out: list[LogEvent] = []
    for m in range(minutes):
        for k in range(events_per_minute):
            name = rotation[k % len(rotation)]
            out.append(_funnel_event(base + timedelta(minutes=m, seconds=k * 5), name))
    return out


# ─── _build_funnel_vectors ─────────────────────────────────────────────────────


def test_build_funnel_vectors_emits_windows_when_stream_long_enough() -> None:
    events = _generate_funnel_stream(WINDOW_MINUTES + 25)
    baseline, data, feat_dim = _build_funnel_vectors(events, FUNNEL_EVENTS)
    assert isinstance(baseline, InMemoryBaselineStore)
    assert data.ndim == 3
    assert data.shape[1] == WINDOW_MINUTES
    assert data.shape[2] == feat_dim
    # feat_dim is len(funnel) + 2 (conversion_rate + error_rate).
    assert feat_dim == len(FUNNEL_EVENTS) + 2


def test_build_funnel_vectors_no_events_raises() -> None:
    base = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    # Only non-funnel events; the helper must filter them all out.
    irrelevant = [
        LogEvent(
            timestamp=base + timedelta(seconds=i),
            level="INFO",
            service="x",
            message="m",
            event_name="not_funnel",
        )
        for i in range(50)
    ]
    with pytest.raises(NoFunnelEventsError, match="no funnel events"):
        _build_funnel_vectors(irrelevant, FUNNEL_EVENTS)


def test_build_funnel_vectors_too_few_minutes_raises() -> None:
    # Only 5 minutes of data — well below WINDOW_MINUTES.
    events = _generate_funnel_stream(5)
    with pytest.raises(NoFunnelEventsError, match="too few minute-buckets"):
        _build_funnel_vectors(events, FUNNEL_EVENTS)


# ─── train_funnel_model ────────────────────────────────────────────────────────


def test_train_funnel_model_happy_path() -> None:
    events = _generate_funnel_stream(WINDOW_MINUTES + 30, events_per_minute=8)
    model, baseline, metrics = train_funnel_model(
        events,
        funnel_events=FUNNEL_EVENTS,
        epochs=2,
        batch_size=8,
        lr=1e-3,
        device="cpu",
        seed=42,
    )
    assert isinstance(model, HybridAnomalyModel)
    assert isinstance(baseline, InMemoryBaselineStore)
    assert isinstance(metrics, TrainMetrics)
    assert len(metrics.epochs) >= 1
    assert metrics.total_sequences > 0
    assert not metrics.diverged


def test_train_funnel_model_empty_funnel_list_raises() -> None:
    events = _generate_funnel_stream(WINDOW_MINUTES + 5)
    with pytest.raises(ValueError, match="must not be empty"):
        train_funnel_model(
            events,
            funnel_events=[],
            epochs=1,
            batch_size=4,
            device="cpu",
            seed=42,
        )


def test_train_funnel_model_no_funnel_events_propagates_error() -> None:
    base = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    irrelevant = [
        LogEvent(
            timestamp=base + timedelta(seconds=i),
            level="INFO",
            service="x",
            message="m",
            event_name="other_event",
        )
        for i in range(50)
    ]
    with pytest.raises(NoFunnelEventsError):
        train_funnel_model(
            irrelevant,
            funnel_events=FUNNEL_EVENTS,
            epochs=1,
            batch_size=4,
            device="cpu",
            seed=42,
        )


def test_train_funnel_model_diverges_on_nan_loss() -> None:
    events = _generate_funnel_stream(WINDOW_MINUTES + 30, events_per_minute=8)

    class _NaNLoss(torch.nn.Module):
        def forward(self, *_args: torch.Tensor, **_kw: torch.Tensor) -> torch.Tensor:
            return torch.tensor(float("nan"), requires_grad=True)

    with patch("src.funnel_trainer.nn.MSELoss", return_value=_NaNLoss()), pytest.raises(
        TrainingDivergedError,
        match="funnel training diverged",
    ):
        train_funnel_model(
            events,
            funnel_events=FUNNEL_EVENTS,
            epochs=2,
            batch_size=8,
            device="cpu",
            seed=42,
        )
