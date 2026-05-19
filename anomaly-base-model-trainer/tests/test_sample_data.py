"""Tests for the synthetic log data generators."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

import pytest
from anomaly_shared.schemas.log_event import LogEvent

from src.sample_data import (
    DEFAULT_FUNNEL_EVENTS,
    DEFAULT_SERVICES,
    generate_anomaly_burst,
    generate_baseline,
)

# ─── generate_baseline ──────────────────────────────────────────────────────


def test_baseline_is_deterministic_under_seed() -> None:
    fixed = datetime(2024, 6, 15, 12, tzinfo=UTC)
    a = list(generate_baseline(days=1, rate_per_min=50, start=fixed, seed=42))
    b = list(generate_baseline(days=1, rate_per_min=50, start=fixed, seed=42))
    assert len(a) == len(b)
    for ev_a, ev_b in zip(a, b, strict=True):
        assert ev_a.timestamp == ev_b.timestamp
        assert ev_a.level == ev_b.level
        assert ev_a.service == ev_b.service


def test_baseline_level_distribution_in_expected_range() -> None:
    events = list(generate_baseline(days=2, rate_per_min=200, seed=7))
    counts = Counter(ev.level for ev in events)
    total = sum(counts.values())
    info_frac = counts["INFO"] / total
    warn_frac = counts.get("WARN", 0) / total
    error_frac = counts.get("ERROR", 0) / total
    # Allow ±3% slack around 95/4/1.
    assert info_frac == pytest.approx(0.95, abs=0.03)
    assert warn_frac == pytest.approx(0.04, abs=0.03)
    assert error_frac == pytest.approx(0.01, abs=0.02)


def test_baseline_events_are_valid_log_events() -> None:
    events = list(generate_baseline(days=1, rate_per_min=10, seed=1))
    assert events
    for ev in events[:50]:
        assert isinstance(ev, LogEvent)
        assert ev.service in DEFAULT_SERVICES
        if ev.event_name is not None:
            assert ev.event_name in DEFAULT_FUNNEL_EVENTS


def test_baseline_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="days"):
        next(generate_baseline(days=0, rate_per_min=10))
    with pytest.raises(ValueError, match="rate_per_min"):
        next(generate_baseline(days=1, rate_per_min=0))


def test_baseline_respects_time_window() -> None:
    end = datetime(2024, 6, 15, 12, tzinfo=UTC)
    events = list(generate_baseline(days=1, rate_per_min=20, start=end, seed=3))
    assert events
    assert all(ev.timestamp <= end for ev in events)
    assert all(ev.timestamp >= end.replace(day=14) for ev in events)


# ─── generate_anomaly_burst ────────────────────────────────────────────────


def test_error_storm_produces_errors() -> None:
    events = list(
        generate_anomaly_burst(
            start=datetime(2024, 6, 15, 12, tzinfo=UTC),
            service="payment-service",
            kind="error_storm",
            duration_sec=60,
            intensity=100,
        ),
    )
    assert len(events) == 100
    assert all(ev.level == "ERROR" for ev in events)
    assert all(ev.service == "payment-service" for ev in events)


def test_funnel_drop_emits_funnel_events() -> None:
    events = list(
        generate_anomaly_burst(
            start=datetime(2024, 6, 15, 12, tzinfo=UTC),
            service="payment-service",
            kind="funnel_drop",
            duration_sec=120,
            intensity=60,
        ),
    )
    assert events
    assert all(ev.event_name in DEFAULT_FUNNEL_EVENTS for ev in events)


def test_anomaly_burst_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="duration_sec"):
        next(
            generate_anomaly_burst(
                start=datetime(2024, 6, 15, tzinfo=UTC),
                service="svc",
                kind="error_storm",
                duration_sec=0,
            ),
        )
    with pytest.raises(ValueError, match="intensity"):
        next(
            generate_anomaly_burst(
                start=datetime(2024, 6, 15, tzinfo=UTC),
                service="svc",
                kind="error_storm",
                duration_sec=10,
                intensity=0,
            ),
        )
