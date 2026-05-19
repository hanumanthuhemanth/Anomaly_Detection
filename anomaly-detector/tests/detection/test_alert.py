"""Tests for the Alert model."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from app.detection.alert import (
    HIGH_THRESHOLD,
    LOW_THRESHOLD,
    MEDIUM_THRESHOLD,
    Alert,
    derive_severity,
)


def _ts() -> datetime:
    return datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC)


# ─── Severity derivation ─────────────────────────────────────────────────────


def test_derive_severity_high() -> None:
    assert derive_severity(HIGH_THRESHOLD) == "HIGH"
    assert derive_severity(0.95) == "HIGH"


def test_derive_severity_medium() -> None:
    assert derive_severity(MEDIUM_THRESHOLD) == "MEDIUM"
    assert derive_severity((HIGH_THRESHOLD + MEDIUM_THRESHOLD) / 2) == "MEDIUM"


def test_derive_severity_low() -> None:
    assert derive_severity(LOW_THRESHOLD) == "LOW"


def test_derive_severity_below_threshold_returns_none() -> None:
    assert derive_severity(0.5) is None


# ─── from_score factory ──────────────────────────────────────────────────────


def test_from_score_builds_high_alert() -> None:
    a = Alert.from_score(
        type="log",
        service="payment-service",
        score=0.95,
        description="rate spike",
        timestamp=_ts(),
    )
    assert a is not None
    assert a.severity == "HIGH"
    assert a.confidence_pct == 95
    assert isinstance(a.id, UUID)


def test_from_score_returns_none_below_low_threshold() -> None:
    assert Alert.from_score(
        type="log", service="svc", score=0.5, description="ok",
        timestamp=_ts(),
    ) is None


def test_from_score_trims_sample_logs_to_10() -> None:
    a = Alert.from_score(
        type="log", service="svc", score=0.95, description="x",
        timestamp=_ts(),
        sample_logs=[f"line-{i}" for i in range(100)],
    )
    assert a is not None
    assert len(a.sample_logs) == 10


def test_from_score_trims_request_ids_to_100() -> None:
    a = Alert.from_score(
        type="log", service="svc", score=0.95, description="x",
        timestamp=_ts(),
        request_ids=[f"r-{i}" for i in range(500)],
    )
    assert a is not None
    assert len(a.request_ids) == 100


# ─── effective_label precedence ─────────────────────────────────────────────


def test_effective_label_prefers_human() -> None:
    a = Alert.from_score(
        type="log", service="svc", score=0.95, description="x", timestamp=_ts(),
    )
    assert a is not None
    a.auto_label = "real"
    a.label = "false"
    assert a.effective_label == "false"


def test_effective_label_falls_back_to_auto() -> None:
    a = Alert.from_score(
        type="log", service="svc", score=0.95, description="x", timestamp=_ts(),
    )
    assert a is not None
    a.auto_label = "real"
    assert a.effective_label == "real"


# ─── Redis roundtrip ────────────────────────────────────────────────────────


def test_to_from_redis_fields_roundtrip() -> None:
    original = Alert.from_score(
        type="log",
        service="payment-service",
        score=0.92,
        description="rate spike",
        timestamp=_ts(),
        sample_logs=["a", "b", "c"],
        affected_users=42,
        model_version="model_20240115.pt",
        request_ids=["r-1", "r-2"],
    )
    assert original is not None
    fields = original.to_redis_fields()
    restored = Alert.from_redis_fields(fields)
    assert restored.id == original.id
    assert restored.service == original.service
    assert restored.score == original.score
    assert restored.severity == original.severity
    assert restored.sample_logs == original.sample_logs
    assert restored.affected_users == original.affected_users
    assert restored.model_version == original.model_version


def test_redis_roundtrip_handles_optional_label() -> None:
    a = Alert.from_score(
        type="log", service="svc", score=0.92, description="x", timestamp=_ts(),
    )
    assert a is not None
    a.label = "real"
    restored = Alert.from_redis_fields(a.to_redis_fields())
    assert restored.label == "real"


def test_redis_roundtrip_funnel_breakdown() -> None:
    a = Alert.from_score(
        type="funnel", service="svc", score=0.92, description="x", timestamp=_ts(),
        funnel_breakdown={"page_view": 1000.0, "purchase": 100.0},
    )
    assert a is not None
    restored = Alert.from_redis_fields(a.to_redis_fields())
    assert restored.funnel_breakdown == {"page_view": 1000.0, "purchase": 100.0}


# ─── SQLite row ─────────────────────────────────────────────────────────────


def test_to_sqlite_row_has_expected_column_count() -> None:
    a = Alert.from_score(
        type="log", service="svc", score=0.92, description="x", timestamp=_ts(),
    )
    assert a is not None
    row = a.to_sqlite_row()
    assert len(row) == 15  # see Alert.to_sqlite_row column ordering
