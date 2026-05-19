"""Streaming log loaders for the trainer.

Two parsers + an auto-detect dispatcher:

* ``load_jsonl``     — JSON object per line, validates against ``LogEvent``.
* ``load_logfmt``    — plain text via a configurable regex.
* ``load_directory`` — walks a folder and dispatches by file extension.

All loaders stream (no whole-file slurp) and gracefully skip malformed lines
with a ``WARNING`` log so a single bad record can't kill a multi-million-line
training run.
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

# Extensions we know how to parse. Sub-suffix .gz is layered on top.
_JSONL_EXTS: frozenset[str] = frozenset({".jsonl", ".json"})
_LOGFMT_EXTS: frozenset[str] = frozenset({".log", ".txt"})

DEFAULT_LOG_FORMAT: str = (
    r"^(?P<timestamp>\S+)\s+(?P<level>\w+)\s+(?P<service>\S+)\s+(?P<message>.*)$"
)
PROGRESS_LOG_EVERY: int = 100_000


def _open_text(path: Path) -> IO[str]:
    """Open a file as text, transparently decoding gzip when extension ends in .gz."""
    if path.suffix == ".gz":
        return cast("IO[str]", gzip.open(path, mode="rt", encoding="utf-8", errors="replace"))
    return path.open(mode="r", encoding="utf-8", errors="replace")


def _open_bytes(path: Path) -> IO[bytes]:
    """Open a file as bytes, transparently decoding gzip."""
    if path.suffix == ".gz":
        return cast("IO[bytes]", gzip.open(path, mode="rb"))
    return path.open(mode="rb")


# ─── JSONL loader ────────────────────────────────────────────────────────────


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


# ─── Plain-text (.log) loader ────────────────────────────────────────────────


def _strip_bom(line: str) -> str:
    """Drop the UTF-8 BOM if present (only matters for the first line of a file)."""
    return line.lstrip("﻿")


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


# ─── Directory dispatcher ───────────────────────────────────────────────────


def load_directory(
    path: Path,
    pattern: str | None = None,
    default_service: str = "unknown",
) -> Iterator[LogEvent]:
    """Recursively walk ``path`` and dispatch each file to the right loader.

    Sort order is deterministic (by filename) so two runs over the same data
    produce identical event sequences.
    """
    if not path.exists():
        msg = f"input path does not exist: {path}"
        raise FileNotFoundError(msg)
    if not path.is_dir():
        msg = f"input path is not a directory: {path}"
        raise NotADirectoryError(msg)

    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        _logger.warning("loader_directory_empty", extra={"path": str(path)})
        return

    total = 0
    for file_path in files:
        loader_kind = _classify(file_path)
        if loader_kind == "jsonl":
            iterator = load_jsonl(file_path)
        elif loader_kind == "logfmt":
            iterator = load_logfmt(file_path, pattern=pattern, default_service=default_service)
        else:
            _logger.warning(
                "loader_unsupported_extension",
                extra={"path": str(file_path), "suffix": file_path.suffix},
            )
            continue
        try:
            for event in iterator:
                total += 1
                if total % PROGRESS_LOG_EVERY == 0:
                    _logger.info("loader_progress", extra={"total": total})
                yield event
        except OSError as exc:
            _logger.warning(
                "loader_file_unreadable",
                extra={"path": str(file_path), "err": str(exc)},
            )
            continue
    _logger.info("loader_directory_complete", extra={"total": total, "files": len(files)})


def _classify(path: Path) -> str | None:
    """Return 'jsonl', 'logfmt', or None for a given file."""
    # Handle .jsonl.gz and .log.gz by stripping the .gz.
    suffix = path.suffix
    inner_suffix = path.with_suffix("").suffix if suffix == ".gz" else suffix
    if inner_suffix in _JSONL_EXTS:
        return "jsonl"
    if inner_suffix in _LOGFMT_EXTS:
        return "logfmt"
    return None


__all__ = [
    "DEFAULT_LOG_FORMAT",
    "PROGRESS_LOG_EVERY",
    "load_directory",
    "load_jsonl",
    "load_logfmt",
]
