"""Streaming JSONL loader for the trainer (T3.3).

Yields ``LogEvent`` instances one at a time from a JSONL file (or its gzip
counterpart). Malformed lines are skipped with a structured WARNING that
includes the file path and line number so a single bad record can't kill
a multi-million-line training run.
"""

from __future__ import annotations

import gzip
import logging
from typing import IO, TYPE_CHECKING, cast

from anomaly_shared.schemas.log_event import LogEvent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_logger = logging.getLogger(__name__)


def _open_bytes(path: Path) -> IO[bytes]:
    """Open a file as bytes, transparently decoding gzip when extension is .gz."""
    if path.suffix == ".gz":
        return cast("IO[bytes]", gzip.open(path, mode="rb"))
    return path.open(mode="rb")


def load_jsonl(path: Path) -> Iterator[LogEvent]:
    """Yield LogEvents from a JSONL (one object per line) file.

    Malformed lines are skipped with a WARNING that includes the file path
    and line number. The reader does NOT load the whole file into memory.
    """
    with _open_bytes(path) as fh:
        for lineno, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                yield LogEvent.from_jsonl_line(stripped.decode("utf-8", errors="replace"), lineno)
            except ValueError as exc:
                _logger.warning(
                    "loader_jsonl_skipped",
                    extra={"path": str(path), "line_no": lineno, "err": str(exc)},
                )


__all__ = ["load_jsonl"]
