"""Tests for the retrain log writer + reader."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.scheduler.retrain_log import (
    RetrainLogEntry,
    RetrainLogWriter,
    RetrainOutcome,
)


def _sample_entry(**overrides: object) -> RetrainLogEntry:
    defaults: dict[str, object] = {
        "date": datetime(2026, 5, 19, 2, 0, tzinfo=UTC),
        "model_version": "model_20260519_weekly.pt",
        "prev_version": "model_20260512_weekly.pt",
        "logs_used": 1_500,
        "human_labels_used": 20,
        "auto_labels_used": 60,
        "far_before": 0.21,
        "far_after": 0.12,
        "threshold_before": 0.85,
        "threshold_after": 0.82,
        "training_duration_mins": 4.5,
        "outcome": RetrainOutcome.SUCCESS,
    }
    defaults.update(overrides)
    return RetrainLogEntry(**defaults)  # type: ignore[arg-type]


@pytest.fixture
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "history" / "retrain_log.json"


async def test_append_single_entry_creates_file(log_path: Path) -> None:
    writer = RetrainLogWriter(log_path)
    await writer.append(_sample_entry())
    assert log_path.exists()  # noqa: ASYNC240


async def test_append_then_read_roundtrip(log_path: Path) -> None:
    writer = RetrainLogWriter(log_path)
    a = _sample_entry()
    await writer.append(a)
    entries = await writer.read_all()
    assert len(entries) == 1
    assert entries[0].model_version == a.model_version
    assert entries[0].outcome == RetrainOutcome.SUCCESS


async def test_appends_are_one_per_line(log_path: Path) -> None:
    writer = RetrainLogWriter(log_path)
    await writer.append(_sample_entry(model_version="model_a.pt"))
    await writer.append(_sample_entry(model_version="model_b.pt"))
    contents = log_path.read_bytes()  # noqa: ASYNC240
    # Two non-empty lines, each is its own valid JSON object.
    lines = [line for line in contents.split(b"\n") if line.strip()]
    assert len(lines) == 2
    for line in lines:
        # parses without raising
        RetrainLogEntry.model_validate_json(line)


async def test_read_returns_entries_in_order(log_path: Path) -> None:
    writer = RetrainLogWriter(log_path)
    for i in range(3):
        await writer.append(_sample_entry(model_version=f"model_{i}.pt"))
    entries = await writer.read_all()
    assert [e.model_version for e in entries] == [
        "model_0.pt",
        "model_1.pt",
        "model_2.pt",
    ]


async def test_read_empty_path_returns_empty_list(log_path: Path) -> None:
    writer = RetrainLogWriter(log_path)
    assert await writer.read_all() == []


async def test_read_skips_corrupt_lines(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(b"not-json\n{}\n")  # noqa: ASYNC240
    writer = RetrainLogWriter(log_path)
    assert await writer.read_all() == []


async def test_concurrent_appends_serialize(log_path: Path) -> None:
    writer = RetrainLogWriter(log_path)
    await asyncio.gather(
        *(writer.append(_sample_entry(model_version=f"m_{i}.pt")) for i in range(20)),
    )
    entries = await writer.read_all()
    assert len(entries) == 20
    versions = {e.model_version for e in entries}
    assert versions == {f"m_{i}.pt" for i in range(20)}


def test_entry_factory_now_stamps_utc() -> None:
    entry = RetrainLogEntry.now(
        model_version=None,
        prev_version="prev.pt",
        logs_used=0,
        human_labels_used=0,
        auto_labels_used=0,
        far_before=0.0,
        far_after=0.0,
        threshold_before=0.85,
        threshold_after=0.85,
        training_duration_mins=0.0,
        outcome=RetrainOutcome.SKIPPED_INSUFFICIENT_DATA,
    )
    assert entry.date.tzinfo is not None


def test_entry_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        RetrainLogEntry(
            date=datetime.now(tz=UTC),
            model_version=None,
            prev_version="x",
            logs_used=0,
            human_labels_used=0,
            auto_labels_used=0,
            far_before=0.0,
            far_after=0.0,
            threshold_before=0.85,
            threshold_after=0.85,
            training_duration_mins=0.0,
            outcome=RetrainOutcome.SUCCESS,
            unexpected="x",  # type: ignore[call-arg]
        )


def test_entry_rejects_out_of_range_far() -> None:
    with pytest.raises(ValidationError):
        _sample_entry(far_before=1.5)


def test_outcome_enum_values_are_stable() -> None:
    """The orchestrator + dashboard rely on these string values not changing."""
    assert RetrainOutcome.SUCCESS.value == "success"
    assert RetrainOutcome.SKIPPED_INSUFFICIENT_DATA.value == "skipped_insufficient_data"
    assert RetrainOutcome.SKIPPED_NO_IMPROVEMENT.value == "skipped_no_improvement"
    assert RetrainOutcome.FAILED.value == "failed"
