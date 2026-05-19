"""Tests for the streaming loaders."""

from __future__ import annotations

import gzip
import logging
from datetime import UTC, datetime
from pathlib import Path

import orjson
import pytest

from src.loader import (
    DEFAULT_LOG_FORMAT,
    load_directory,
    load_jsonl,
    load_logfmt,
)


def _jsonl_payload(service: str = "svc", level: str = "INFO") -> dict[str, str]:
    return {
        "timestamp": "2024-01-15T10:00:00Z",
        "level": level,
        "service": service,
        "message": "hello",
    }


def _write_jsonl(path: Path, lines: list[dict[str, str] | str]) -> None:
    with path.open("wb") as fh:
        for entry in lines:
            if isinstance(entry, dict):
                fh.write(orjson.dumps(entry) + b"\n")
            else:
                fh.write(entry.encode("utf-8") + b"\n")


# ─── JSONL loader ───────────────────────────────────────────────────────────


def test_load_jsonl_happy_path(tmp_path: Path) -> None:
    p = tmp_path / "logs.jsonl"
    _write_jsonl(p, [_jsonl_payload(service=f"svc-{i}") for i in range(3)])
    events = list(load_jsonl(p))
    assert len(events) == 3
    assert events[0].service == "svc-0"


def test_load_jsonl_skips_malformed(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    p = tmp_path / "mixed.jsonl"
    _write_jsonl(
        p,
        [_jsonl_payload(), "{not valid json", _jsonl_payload(service="svc-2")],
    )
    with caplog.at_level(logging.WARNING, logger="src.loader"):
        events = list(load_jsonl(p))
    assert len(events) == 2
    assert any(r.msg == "loader_jsonl_skipped" for r in caplog.records)


def test_load_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    p = tmp_path / "blanks.jsonl"
    p.write_bytes(
        orjson.dumps(_jsonl_payload())
        + b"\n\n  \n"
        + orjson.dumps(_jsonl_payload(service="svc-2"))
        + b"\n",
    )
    events = list(load_jsonl(p))
    assert len(events) == 2


def test_load_jsonl_gzip(tmp_path: Path) -> None:
    p = tmp_path / "logs.jsonl.gz"
    with gzip.open(p, "wb") as fh:
        for i in range(5):
            fh.write(orjson.dumps(_jsonl_payload(service=f"svc-{i}")) + b"\n")
    events = list(load_jsonl(p))
    assert len(events) == 5


def test_load_jsonl_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "empty.jsonl"
    p.write_bytes(b"")
    assert list(load_jsonl(p)) == []


# ─── Logfmt loader ──────────────────────────────────────────────────────────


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
    with caplog.at_level(logging.WARNING, logger="src.loader"):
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
    with caplog.at_level(logging.WARNING, logger="src.loader"):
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
    # The default regex uses \S+ for timestamp which won't match this format,
    # but the caller can override with a space-tolerant pattern.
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
    with caplog.at_level(logging.WARNING, logger="src.loader"):
        events = list(load_logfmt(p))
    assert events == []
    assert any(r.msg == "loader_logfmt_validation_failed" for r in caplog.records)


# ─── Directory dispatcher ───────────────────────────────────────────────────


def test_load_directory_mixed_formats(tmp_path: Path) -> None:
    # JSONL file.
    _write_jsonl(tmp_path / "a.jsonl", [_jsonl_payload(service="a-svc")])
    # Logfmt file.
    (tmp_path / "b.log").write_text("2024-01-15T10:00:00Z INFO b-svc hello\n")
    # Unsupported file (should be skipped, not error).
    (tmp_path / "c.parquet").write_bytes(b"binary data")
    events = list(load_directory(tmp_path))
    services = {e.service for e in events}
    assert services == {"a-svc", "b-svc"}


def test_load_directory_recurses(tmp_path: Path) -> None:
    sub = tmp_path / "nested" / "deeper"
    sub.mkdir(parents=True)
    _write_jsonl(sub / "x.jsonl", [_jsonl_payload(service="deep")])
    events = list(load_directory(tmp_path))
    assert events[0].service == "deep"


def test_load_directory_deterministic_order(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "b.jsonl", [_jsonl_payload(service="b")])
    _write_jsonl(tmp_path / "a.jsonl", [_jsonl_payload(service="a")])
    events = list(load_directory(tmp_path))
    assert [e.service for e in events] == ["a", "b"]


def test_load_directory_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(load_directory(tmp_path / "absent"))


def test_load_directory_non_directory_raises(tmp_path: Path) -> None:
    f = tmp_path / "file.jsonl"
    _write_jsonl(f, [_jsonl_payload()])
    with pytest.raises(NotADirectoryError):
        list(load_directory(f))


def test_load_directory_empty_dir_yields_nothing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="src.loader"):
        events = list(load_directory(tmp_path))
    assert events == []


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
