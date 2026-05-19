"""Append-only JSONL log of weekly retrain runs.

One ``RetrainLogEntry`` JSON object per line is appended to
``settings.history_dir / retrain_log.json`` after every retrain attempt
— successful, skipped, or failed. The file is rotated only by the
operator; the writer never truncates.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

import aiofiles
import orjson
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from pathlib import Path

_logger = logging.getLogger(__name__)


class RetrainOutcome(StrEnum):
    """Terminal state of a single retrain run."""

    SUCCESS = "success"
    SKIPPED_INSUFFICIENT_DATA = "skipped_insufficient_data"
    SKIPPED_NO_IMPROVEMENT = "skipped_no_improvement"
    FAILED = "failed"


class RetrainLogEntry(BaseModel):
    """One row in the retrain log."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    date: datetime
    model_version: str | None
    prev_version: str
    logs_used: int = Field(ge=0)
    human_labels_used: int = Field(ge=0)
    auto_labels_used: int = Field(ge=0)
    far_before: float = Field(ge=0.0, le=1.0)
    far_after: float = Field(ge=0.0, le=1.0)
    threshold_before: float = Field(ge=0.0, le=1.0)
    threshold_after: float = Field(ge=0.0, le=1.0)
    training_duration_mins: float = Field(ge=0.0)
    outcome: RetrainOutcome
    error: str | None = None

    @classmethod
    def now(cls, **fields: object) -> RetrainLogEntry:
        """Convenience factory that stamps ``date=datetime.now(UTC)``."""
        return cls(date=datetime.now(tz=UTC), **fields)  # type: ignore[arg-type]


def _append_sync(path: Path, line: bytes) -> None:
    """Open + write + fsync synchronously. Called via asyncio.to_thread."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


class RetrainLogWriter:
    """Serialized append-only writer for the retrain JSONL log."""

    def __init__(self, path: Path) -> None:
        """Initialize the writer; the file is lazily created on first append."""
        self._path = path
        self._lock = asyncio.Lock()

    @property
    def path(self) -> Path:
        """Return the path being appended to."""
        return self._path

    async def append(self, entry: RetrainLogEntry) -> None:
        """Append one JSON-encoded entry + newline. Durable on return (fsync)."""
        line = orjson.dumps(entry.model_dump(mode="json")) + b"\n"
        async with self._lock:
            await asyncio.to_thread(_append_sync, self._path, line)
        _logger.info(
            "retrain_log_append",
            extra={
                "outcome": entry.outcome,
                "model_version": entry.model_version,
                "prev_version": entry.prev_version,
            },
        )

    async def read_all(self) -> list[RetrainLogEntry]:
        """Return every entry in the log; empty list when the file is absent."""
        if not self._path.exists():
            return []
        out: list[RetrainLogEntry] = []
        async with aiofiles.open(self._path, "rb") as fh:
            async for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    out.append(RetrainLogEntry.model_validate_json(stripped))
                except Exception:
                    _logger.exception(
                        "retrain_log_skip_corrupt",
                        extra={"line": stripped[:200].decode(errors="replace")},
                    )
        return out


__all__ = ["RetrainLogEntry", "RetrainLogWriter", "RetrainOutcome"]
