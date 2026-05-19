"""Tests for the directory dispatcher (T3.5).

JSONL and logfmt loader unit tests live in their own files
(``test_loader_jsonl.py``, ``test_loader_logfmt.py``). This file only
exercises the top-level ``load_directory`` dispatcher behaviour.
"""

from __future__ import annotations

import logging
from pathlib import Path

import orjson
import pytest

from src.loader import load_directory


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


def test_load_directory_dispatches_log_extension(tmp_path: Path) -> None:
    (tmp_path / "x.log").write_text("2024-01-15T10:00:00Z WARN x-svc oops\n")
    events = list(load_directory(tmp_path))
    assert len(events) == 1
    assert events[0].service == "x-svc"


def test_load_directory_handles_gzip_extensions(tmp_path: Path) -> None:
    import gzip

    with gzip.open(tmp_path / "y.jsonl.gz", "wb") as fh:
        fh.write(orjson.dumps(_jsonl_payload(service="y-svc")) + b"\n")
    events = list(load_directory(tmp_path))
    assert len(events) == 1
    assert events[0].service == "y-svc"
