"""Tests for the logfmt loader (T3.4)."""

from __future__ import annotations

import gzip
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.loader_logfmt import DEFAULT_LOG_FORMAT, load_logfmt


def test_load_logfmt_default_pattern(tmp_path: Path) -> None:
    p = tmp_path / "app.log"
    p.write_text(
        "2024-01-15T10:00:00Z INFO     payment-service charge ok\n"
        "2024-01-15T10:00:01Z ERROR    payment-service gateway timeout\n",
    )
    events = list(load_logfmt(p))
    assert len(events) == 2
    assert events[0].service == "payment-service"
    assert events[1].level == "ERROR"
    assert events[0].timestamp == datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC)


def test_load_logfmt_skips_unmatched_lines(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    p = tmp_path / "app.log"
    p.write_text(
        "onlyword\n"  # too few fields to match the regex
        "2024-01-15T10:00:00Z INFO svc message\n",
    )
    with caplog.at_level(logging.WARNING, logger="src.loader_logfmt"):
        events = list(load_logfmt(p))
    assert len(events) == 1
    assert any(r.msg == "loader_logfmt_skipped" for r in caplog.records)


def test_load_logfmt_uses_default_service_when_missing(tmp_path: Path) -> None:
    # A pattern that doesn't capture 'service'.
    p = tmp_path / "app.log"
    p.write_text("2024-01-15T10:00:00Z INFO  hello world\n")
    custom = r"^(?P<timestamp>\S+)\s+(?P<level>\w+)\s+(?P<message>.*)$"
    events = list(load_logfmt(p, pattern=custom, default_service="default-svc"))
    assert events[0].service == "default-svc"


def test_load_logfmt_handles_missing_timestamp_gracefully(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    p = tmp_path / "app.log"
    p.write_text(" INFO svc message\n")  # pattern won't match (no timestamp)
    with caplog.at_level(logging.WARNING, logger="src.loader_logfmt"):
        events = list(load_logfmt(p))
    assert events == []


def test_load_logfmt_gzip(tmp_path: Path) -> None:
    p = tmp_path / "app.log.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write("2024-01-15T10:00:00Z INFO svc hello\n")
    events = list(load_logfmt(p))
    assert len(events) == 1


def test_load_logfmt_alternative_timestamp_format(tmp_path: Path) -> None:
    """A regex that captures a space-bearing timestamp should still parse correctly."""
    p = tmp_path / "app.log"
    p.write_text("2024-01-15 10:00:00 INFO svc message\n")
    custom = (
        r"^(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+"
        r"(?P<level>\w+)\s+(?P<service>\S+)\s+(?P<message>.*)$"
    )
    events = list(load_logfmt(p, pattern=custom))
    assert len(events) == 1
    assert events[0].timestamp.tzinfo == UTC


def test_load_logfmt_unparseable_timestamp_skipped(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    p = tmp_path / "app.log"
    p.write_text("not-a-timestamp INFO svc message\n")
    with caplog.at_level(logging.WARNING, logger="src.loader_logfmt"):
        events = list(load_logfmt(p))
    assert events == []
    assert any(r.msg == "loader_logfmt_validation_failed" for r in caplog.records)


def test_default_pattern_matches_canonical_form() -> None:
    """Sanity check on the default regex used by load_logfmt."""
    import re

    match = re.match(
        DEFAULT_LOG_FORMAT,
        "2024-01-15T10:00:00Z INFO svc some message here",
    )
    assert match is not None
    assert match.group("level") == "INFO"
    assert match.group("service") == "svc"
