"""Tests for the JSONL loader (T3.3)."""

from __future__ import annotations

import gzip
import logging
from pathlib import Path

import orjson
import pytest

from src.loader_jsonl import load_jsonl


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
    with caplog.at_level(logging.WARNING, logger="src.loader_jsonl"):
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
