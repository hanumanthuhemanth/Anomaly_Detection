"""Streaming plain-text log-format loader for the trainer (T3.4).

Parses lines via a configurable regex (default captures
``timestamp level service message``). Lines that don't match are skipped
with a WARNING so a single bad record can't kill a long training run.
"""

from __future__ import annotations

import gzip
import logging
import re
from datetime import UTC, datetime
from typing import IO, TYPE_CHECKING, cast

from anomaly_shared.schemas.log_event import LogEvent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_logger = logging.getLogger(__name__)

DEFAULT_LOG_FORMAT: str = (
    r"^(?P<timestamp>\S+)\s+(?P<level>\w+)\s+(?P<service>\S+)\s+(?P<message>.*)$"
)


def _open_text(path: Path) -> IO[str]:
    """Open a file as text, transparently decoding gzip when extension is .gz."""
    if path.suffix == ".gz":
        return cast("IO[str]", gzip.open(path, mode="rt", encoding="utf-8", errors="replace"))
    return path.open(mode="r", encoding="utf-8", errors="replace")


def _strip_bom(line: str) -> str:
    """Drop the UTF-8 BOM if present (only matters for the first line of a file)."""
    return line.lstrip("﻿")


def _parse_timestamp(raw: str) -> datetime:
    """Parse a timestamp string, allowing trailing Z and tolerating naive form."""
    if not raw:
        msg = "empty timestamp"
        raise ValueError(msg)
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        # Fall back to a few common formats before giving up.
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                dt = datetime.strptime(raw, fmt)  # noqa: DTZ007
                break
            except ValueError:
                continue
        else:
            msg = f"unparseable timestamp: {raw!r}"
            raise ValueError(msg) from None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def load_logfmt(
    path: Path,
    pattern: str | None = None,
    default_service: str = "unknown",
) -> Iterator[LogEvent]:
    """Yield LogEvents from a plain-text log file via a configurable regex.

    The default pattern captures ``timestamp level service message``. Lines
    that don't match are skipped with a WARNING (the line number is included
    so operators can fix a single bad record without scrapping the run).
    """
    compiled = re.compile(pattern or DEFAULT_LOG_FORMAT)
    with _open_text(path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = _strip_bom(raw_line.rstrip("\n").rstrip("\r"))
            if not line:
                continue
            match = compiled.match(line)
            if match is None:
                _logger.warning(
                    "loader_logfmt_skipped",
                    extra={"path": str(path), "line_no": lineno, "reason": "no_match"},
                )
                continue
            groups = match.groupdict()
            try:
                yield LogEvent.model_validate({
                    "timestamp": _parse_timestamp(groups.get("timestamp", "")),
                    "level": groups.get("level", "INFO"),
                    "service": groups.get("service") or default_service,
                    "message": groups.get("message", ""),
                })
            except (ValueError, TypeError) as exc:
                _logger.warning(
                    "loader_logfmt_validation_failed",
                    extra={"path": str(path), "line_no": lineno, "err": str(exc)},
                )


__all__ = ["DEFAULT_LOG_FORMAT", "load_logfmt"]
