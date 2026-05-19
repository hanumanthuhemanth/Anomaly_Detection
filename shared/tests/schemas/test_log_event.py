"""Tests for the LogEvent schema."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta, timezone

import orjson
import pytest
from pydantic import ValidationError

from anomaly_shared.schemas.log_event import (
    MAX_MESSAGE_LENGTH,
    SERVICE_REGEX,
    TRUNCATION_SUFFIX,
    LogEvent,
)  # isort: skip

# ─── Happy path ──────────────────────────────────────────────────────────────


def test_minimum_valid_event() -> None:
    event = LogEvent(
        timestamp=datetime(2024, 1, 15, 10, 23, 1, tzinfo=UTC),
        level="ERROR",
        service="payment-service",
        message="gateway timeout after 12ms",
    )
    assert event.level == "ERROR"
    assert event.service == "payment-service"
    assert event.user_id is None
    assert event.metadata is None


def test_full_event_with_optionals() -> None:
    event = LogEvent(
        timestamp="2024-01-15T10:23:01Z",
        level="INFO",
        service="auth-service",
        message="user logged in",
        user_id="u_123",
        session_id="s_789",
        event_name="login",
        metadata={"client": "web", "version": "1.2"},
    )
    assert event.user_id == "u_123"
    assert event.event_name == "login"
    assert event.metadata == {"client": "web", "version": "1.2"}


# ─── Timestamp coercion ──────────────────────────────────────────────────────


def test_iso_string_with_z_suffix() -> None:
    event = LogEvent(
        timestamp="2024-01-15T10:23:01Z",
        level="INFO",
        service="svc",
        message="ok",
    )
    assert event.timestamp == datetime(2024, 1, 15, 10, 23, 1, tzinfo=UTC)


def test_iso_string_with_offset() -> None:
    event = LogEvent(
        timestamp="2024-01-15T10:23:01+05:30",
        level="INFO",
        service="svc",
        message="ok",
    )
    assert event.timestamp.utcoffset() == timedelta(hours=5, minutes=30)


def test_naive_datetime_coerced_to_utc() -> None:
    naive = datetime(2024, 1, 15, 10, 23, 1)  # noqa: DTZ001
    event = LogEvent(timestamp=naive, level="INFO", service="svc", message="ok")
    assert event.timestamp.tzinfo == UTC


def test_aware_datetime_preserved() -> None:
    aware = datetime(2024, 1, 15, 10, 23, 1, tzinfo=timezone(timedelta(hours=-5)))
    event = LogEvent(timestamp=aware, level="INFO", service="svc", message="ok")
    assert event.timestamp.utcoffset() == timedelta(hours=-5)


def test_future_timestamps_accepted() -> None:
    """Real systems sometimes emit slightly future timestamps due to clock skew."""
    future = datetime(2099, 1, 1, tzinfo=UTC)
    event = LogEvent(timestamp=future, level="INFO", service="svc", message="ok")
    assert event.timestamp == future


def test_malformed_timestamp_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        LogEvent(timestamp="not-a-date", level="INFO", service="svc", message="ok")
    assert "iso 8601" in str(exc.value).lower()


def test_non_string_non_datetime_timestamp_rejected() -> None:
    with pytest.raises(ValidationError):
        LogEvent(timestamp=12345, level="INFO", service="svc", message="ok")


# ─── Level normalization ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("info", "INFO"), ("Info", "INFO"), ("INFO", "INFO"), ("  error  ", "ERROR")],
)
def test_level_uppercased(raw: str, expected: str) -> None:
    event = LogEvent(timestamp="2024-01-15T10:00:00Z", level=raw, service="svc", message="ok")
    assert event.level == expected


def test_unknown_level_rejected() -> None:
    with pytest.raises(ValidationError):
        LogEvent(timestamp="2024-01-15T10:00:00Z", level="VERBOSE", service="svc", message="ok")


# ─── Service field ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "service",
    ["payment-service", "auth_v2", "svc.api", "abc", "A1.B2-C3_D4"],
)
def test_service_allowed_chars(service: str) -> None:
    event = LogEvent(timestamp="2024-01-15T10:00:00Z", level="INFO", service=service, message="ok")
    assert event.service == service


@pytest.mark.parametrize(
    "service",
    ["", "svc with space", "svc/slash", "svc!bang", "svc#hash", "ünicode"],
)
def test_service_disallowed_chars(service: str) -> None:
    with pytest.raises(ValidationError):
        LogEvent(timestamp="2024-01-15T10:00:00Z", level="INFO", service=service, message="ok")


def test_service_length_cap() -> None:
    with pytest.raises(ValidationError):
        LogEvent(
            timestamp="2024-01-15T10:00:00Z",
            level="INFO",
            service="a" * 129,
            message="ok",
        )


# ─── Message truncation ──────────────────────────────────────────────────────


def test_oversized_message_truncated_with_suffix(caplog: pytest.LogCaptureFixture) -> None:
    long = "x" * (MAX_MESSAGE_LENGTH + 500)
    with caplog.at_level(logging.WARNING, logger="anomaly_shared.schemas.log_event"):
        event = LogEvent(
            timestamp="2024-01-15T10:00:00Z",
            level="INFO",
            service="svc",
            message=long,
        )
    assert event.message.endswith(TRUNCATION_SUFFIX)
    assert len(event.message) == MAX_MESSAGE_LENGTH
    # The body must NEVER be logged — only the lengths.
    assert all("xxxxx" not in r.message for r in caplog.records)


def test_message_at_max_length_unchanged() -> None:
    msg = "x" * MAX_MESSAGE_LENGTH
    event = LogEvent(
        timestamp="2024-01-15T10:00:00Z",
        level="INFO",
        service="svc",
        message=msg,
    )
    assert event.message == msg


# ─── Extra-field policy ──────────────────────────────────────────────────────


def test_extra_field_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        LogEvent(
            timestamp="2024-01-15T10:00:00Z",
            level="INFO",
            service="svc",
            message="ok",
            unexpected="field",  # type: ignore[call-arg]
        )
    assert "extra" in str(exc.value).lower() or "unexpected" in str(exc.value).lower()


# ─── Required-field enforcement ──────────────────────────────────────────────


def test_missing_required_field_rejected() -> None:
    with pytest.raises(ValidationError):
        LogEvent.model_validate({"timestamp": "2024-01-15T10:00:00Z", "level": "INFO"})


# ─── from_jsonl_line ─────────────────────────────────────────────────────────


def test_from_jsonl_line_happy_path() -> None:
    payload = {
        "timestamp": "2024-01-15T10:00:00Z",
        "level": "INFO",
        "service": "svc",
        "message": "ok",
    }
    line = orjson.dumps(payload).decode()
    event = LogEvent.from_jsonl_line(line)
    assert event.service == "svc"


def test_from_jsonl_line_strips_whitespace_and_newlines() -> None:
    payload = {
        "timestamp": "2024-01-15T10:00:00Z",
        "level": "INFO",
        "service": "svc",
        "message": "ok",
    }
    line = "   " + orjson.dumps(payload).decode() + "\n  "
    event = LogEvent.from_jsonl_line(line)
    assert event.service == "svc"


def test_from_jsonl_line_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        LogEvent.from_jsonl_line("")


def test_from_jsonl_line_empty_with_line_number() -> None:
    with pytest.raises(ValueError, match="empty line at 42"):
        LogEvent.from_jsonl_line("", line_number=42)


def test_from_jsonl_line_invalid_json_raises() -> None:
    with pytest.raises(ValueError, match="invalid JSON"):
        LogEvent.from_jsonl_line("{not json")


def test_from_jsonl_line_invalid_json_with_line_number() -> None:
    with pytest.raises(ValueError, match="invalid JSON at line 7"):
        LogEvent.from_jsonl_line("{not json", line_number=7)


def test_from_jsonl_line_non_object_raises() -> None:
    with pytest.raises(ValueError, match="expected JSON object"):
        LogEvent.from_jsonl_line("[1, 2, 3]")


def test_from_jsonl_line_validation_error_propagates() -> None:
    payload = {"timestamp": "bad-date", "level": "INFO", "service": "svc", "message": "ok"}
    line = orjson.dumps(payload).decode()
    with pytest.raises(ValidationError):
        LogEvent.from_jsonl_line(line)


# ─── Module-level constants sanity ───────────────────────────────────────────


def test_service_regex_matches_a_simple_name() -> None:
    import re

    assert re.match(SERVICE_REGEX, "payment-service") is not None
    assert re.match(SERVICE_REGEX, "bad service") is None
