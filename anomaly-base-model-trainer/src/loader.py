"""Auto-detect directory dispatcher for the trainer (T3.5).

Walks an input directory and dispatches each file to the right streaming
loader based on extension:

* ``.jsonl`` / ``.json`` / ``.jsonl.gz`` → :func:`load_jsonl`
* ``.log``   / ``.txt``  / ``.log.gz``   → :func:`load_logfmt`
* anything else                          → skipped with a WARNING

This module also re-exports ``load_jsonl`` / ``load_logfmt`` /
``DEFAULT_LOG_FORMAT`` so callers can keep using ``from src.loader import …``
without caring about the underlying file layout.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.loader_jsonl import load_jsonl
from src.loader_logfmt import DEFAULT_LOG_FORMAT, load_logfmt

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from anomaly_shared.schemas.log_event import LogEvent

_logger = logging.getLogger(__name__)

# Extensions we know how to parse. Sub-suffix .gz is layered on top.
_JSONL_EXTS: frozenset[str] = frozenset({".jsonl", ".json"})
_LOGFMT_EXTS: frozenset[str] = frozenset({".log", ".txt"})

PROGRESS_LOG_EVERY: int = 100_000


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
