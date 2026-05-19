"""Model weight versioning under ``model_dir``.

Every save writes a date-stamped ``.pt`` file and updates ``latest.txt`` to
point at it. Files are never overwritten — a same-day collision appends
``_NN``. A ``filelock`` serializes concurrent writers; reads are lock-free.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import torch
from filelock import FileLock

if TYPE_CHECKING:
    from pathlib import Path

_logger = logging.getLogger(__name__)

LATEST_FILE: str = "latest.txt"
LOCK_FILE: str = ".lock"
MODEL_SUFFIX: str = ".pt"


@dataclass
class ModelVersionInfo:
    """Metadata for a single saved model version."""

    name: str
    path: Path
    size_bytes: int
    mtime: datetime


class ModelVersionStore:
    """Manages versioned model weight files under ``model_dir``."""

    def __init__(self, model_dir: Path) -> None:
        """Open a store rooted at ``model_dir`` (created on first use)."""
        self._dir = model_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock_path = self._dir / LOCK_FILE
        self._latest_path = self._dir / LATEST_FILE

    # ── Save ─────────────────────────────────────────────────────────────

    def _next_name(self, label: str) -> str:
        """Compose a non-colliding filename for today's date + label."""
        today = datetime.now(tz=UTC).strftime("%Y%m%d")
        base = f"model_{today}_{label}"
        candidate = f"{base}{MODEL_SUFFIX}"
        if not (self._dir / candidate).exists():
            return candidate
        for n in range(1, 1000):
            candidate = f"{base}_{n:02d}{MODEL_SUFFIX}"
            if not (self._dir / candidate).exists():
                return candidate
        msg = f"too many collisions for {base!r} today; clean up older files"
        raise RuntimeError(msg)

    async def save(self, state_dict: dict[str, Any], label: str = "weekly") -> str:
        """Persist ``state_dict`` and update ``latest.txt``. Returns the filename."""
        if not state_dict:
            msg = "refusing to save empty state_dict"
            raise ValueError(msg)

        # Serialize concurrent saves with a file-system lock.
        def _write() -> str:
            with FileLock(str(self._lock_path)):
                name = self._next_name(label)
                target = self._dir / name
                tmp = target.with_suffix(target.suffix + ".tmp")
                torch.save(state_dict, tmp)
                tmp.replace(target)
                self._latest_path.write_text(name, encoding="utf-8")
                return name

        return await asyncio.to_thread(_write)

    # ── Load ─────────────────────────────────────────────────────────────

    async def load(self) -> tuple[dict[str, Any] | None, str | None]:
        """Return ``(state_dict, filename)`` for the version named in ``latest.txt``.

        ``(None, None)`` when the pointer is missing or the file it points to is
        gone (corrupted setup). A WARNING is logged in the corrupt case.
        """
        return await asyncio.to_thread(self._read_latest)

    def _read_latest(self) -> tuple[dict[str, Any] | None, str | None]:  # noqa: PLR0911
        if not self._latest_path.exists():
            return None, None
        try:
            name = self._latest_path.read_text(encoding="utf-8").strip()
        except OSError:
            _logger.exception("model_load_latest_pointer_unreadable")
            return None, None
        if not name:
            return None, None
        target = self._dir / name
        if not target.exists():
            _logger.warning(
                "model_load_pointer_dangling",
                extra={"model_name": name, "model_dir": str(self._dir)},
            )
            return None, None
        try:
            state_dict = torch.load(target, map_location="cpu", weights_only=True)
        except Exception:
            _logger.exception("model_load_failed", extra={"model_name": name})
            return None, None
        if not isinstance(state_dict, dict):
            _logger.warning(
                "model_load_non_dict_payload",
                extra={"model_name": name, "type": type(state_dict).__name__},
            )
            return None, None
        return state_dict, name

    # ── Rollback ─────────────────────────────────────────────────────────

    async def rollback(self, version: str) -> None:
        """Repoint ``latest.txt`` at ``version`` (must already exist on disk)."""
        target = self._dir / version
        if not target.exists() or target.suffix != MODEL_SUFFIX:
            msg = f"refusing to roll back to unknown version: {version!r}"
            raise ValueError(msg)

        def _write() -> None:
            with FileLock(str(self._lock_path)):
                self._latest_path.write_text(version, encoding="utf-8")

        await asyncio.to_thread(_write)

    # ── List ─────────────────────────────────────────────────────────────

    def list_versions(self) -> list[ModelVersionInfo]:
        """All ``.pt`` files in ``model_dir`` sorted newest-first by mtime."""
        infos: list[ModelVersionInfo] = []
        for path in self._dir.iterdir():
            if not (path.is_file() and path.suffix == MODEL_SUFFIX):
                continue
            stat = path.stat()
            infos.append(
                ModelVersionInfo(
                    name=path.name,
                    path=path,
                    size_bytes=stat.st_size,
                    mtime=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
                ),
            )
        infos.sort(key=lambda v: v.mtime, reverse=True)
        return infos

    # ── Current ──────────────────────────────────────────────────────────

    def current_version(self) -> str | None:
        """Return the filename in ``latest.txt`` (without loading the model)."""
        if not self._latest_path.exists():
            return None
        try:
            return self._latest_path.read_text(encoding="utf-8").strip() or None
        except OSError:
            return None


__all__ = ["LATEST_FILE", "ModelVersionInfo", "ModelVersionStore"]
