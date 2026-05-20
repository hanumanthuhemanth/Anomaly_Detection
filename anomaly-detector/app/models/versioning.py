"""Model weight versioning under ``model_dir``.

Every save writes a date-stamped ``.pt`` file and updates ``latest_<kind>.txt``
to point at it. Files are never overwritten — a same-day collision appends
``_NN``. A ``filelock`` serializes concurrent writers; reads are lock-free.

The store is "kind-aware" — a single ``model_dir`` can hold independent
versions of the log model AND the funnel model, each tracked by its own
``latest_<kind>.txt`` pointer:

    data/models/
      ├── model_log_base.pt          ← log model (trainer's default name)
      ├── model_log_20260105_weekly.pt
      ├── latest.txt                 ← backward-compat alias for latest_log.txt
      ├── latest_log.txt
      ├── model_funnel_base.pt       ← funnel model
      └── latest_funnel.txt

Backward-compat: a store with ``kind="log"`` still reads ``latest.txt`` if
``latest_log.txt`` is absent, and writes to BOTH on save so older deploys
that look only at ``latest.txt`` continue to find the current log model.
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

# Legacy single-pointer filename. Kept for backward-compat with the log model
# only — funnel uses ``latest_funnel.txt`` exclusively.
LEGACY_LATEST_FILE: str = "latest.txt"
# Backward-compat alias: existing operator scripts + tests import LATEST_FILE.
LATEST_FILE: str = LEGACY_LATEST_FILE
LOCK_FILE: str = ".lock"
MODEL_SUFFIX: str = ".pt"

# Allowed model kinds. Drives the filename + pointer prefixes.
KIND_LOG: str = "log"
KIND_FUNNEL: str = "funnel"
_ALLOWED_KINDS: frozenset[str] = frozenset({KIND_LOG, KIND_FUNNEL})


@dataclass
class ModelVersionInfo:
    """Metadata for a single saved model version."""

    name: str
    path: Path
    size_bytes: int
    mtime: datetime


class ModelVersionStore:
    """Kind-aware versioned model weights under ``model_dir``."""

    def __init__(self, model_dir: Path, kind: str = KIND_LOG) -> None:
        """Open a store for ``kind`` rooted at ``model_dir``.

        Args:
            model_dir: directory holding every kind's weights side-by-side
            kind: which model family this store manages ("log" or "funnel")
        """
        if kind not in _ALLOWED_KINDS:
            msg = f"unknown model kind: {kind!r} (must be one of {sorted(_ALLOWED_KINDS)})"
            raise ValueError(msg)
        self._dir = model_dir
        self._kind = kind
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock_path = self._dir / LOCK_FILE
        self._latest_path = self._dir / f"latest_{kind}.txt"
        # Legacy pointer is only honored for the log kind (preserves the
        # pre-split behaviour for operators who still hand-edit latest.txt).
        self._legacy_latest_path = (
            self._dir / LEGACY_LATEST_FILE if kind == KIND_LOG else None
        )

    @property
    def kind(self) -> str:
        """Which model kind this store manages."""
        return self._kind

    # ── Save ─────────────────────────────────────────────────────────────

    def _next_name(self, label: str) -> str:
        """Compose a non-colliding filename for today's date + label."""
        today = datetime.now(tz=UTC).strftime("%Y%m%d")
        base = f"model_{self._kind}_{today}_{label}"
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
        """Persist ``state_dict`` and update the kind's latest pointer.

        Returns the filename. For the log kind, ``latest.txt`` is also
        updated so legacy operator scripts that read it keep working.
        """
        if not state_dict:
            msg = "refusing to save empty state_dict"
            raise ValueError(msg)

        def _write() -> str:
            with FileLock(str(self._lock_path)):
                name = self._next_name(label)
                target = self._dir / name
                tmp = target.with_suffix(target.suffix + ".tmp")
                torch.save(state_dict, tmp)
                tmp.replace(target)
                self._latest_path.write_text(name, encoding="utf-8")
                if self._legacy_latest_path is not None:
                    self._legacy_latest_path.write_text(name, encoding="utf-8")
                return name

        return await asyncio.to_thread(_write)

    # ── Load ─────────────────────────────────────────────────────────────

    async def load(self) -> tuple[dict[str, Any] | None, str | None]:
        """Return ``(state_dict, filename)`` for the version named by the pointer.

        ``(None, None)`` when no pointer is set or the file it points to is
        missing. For ``kind="log"``, falls back to the legacy ``latest.txt``
        if ``latest_log.txt`` is absent.
        """
        return await asyncio.to_thread(self._read_latest)

    def _resolve_latest_pointer(self) -> Path | None:
        """Return the pointer file that's actually present (kind-specific first)."""
        if self._latest_path.exists():
            return self._latest_path
        if self._legacy_latest_path is not None and self._legacy_latest_path.exists():
            return self._legacy_latest_path
        return None

    def _read_latest(self) -> tuple[dict[str, Any] | None, str | None]:  # noqa: PLR0911
        pointer = self._resolve_latest_pointer()
        if pointer is None:
            return None, None
        try:
            name = pointer.read_text(encoding="utf-8").strip()
        except OSError:
            _logger.exception("model_load_latest_pointer_unreadable")
            return None, None
        if not name:
            return None, None
        target = self._dir / name
        if not target.exists():
            _logger.warning(
                "model_load_pointer_dangling",
                extra={
                    "model_name": name,
                    "model_dir": str(self._dir),
                    "kind": self._kind,
                },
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
        """Repoint this kind's latest pointer at ``version`` (must already exist)."""
        target = self._dir / version
        if not target.exists() or target.suffix != MODEL_SUFFIX:
            msg = f"refusing to roll back to unknown version: {version!r}"
            raise ValueError(msg)

        def _write() -> None:
            with FileLock(str(self._lock_path)):
                self._latest_path.write_text(version, encoding="utf-8")
                # Keep the legacy pointer in sync for the log kind.
                if self._legacy_latest_path is not None:
                    self._legacy_latest_path.write_text(version, encoding="utf-8")

        await asyncio.to_thread(_write)

    # ── List ─────────────────────────────────────────────────────────────

    def list_versions(self) -> list[ModelVersionInfo]:
        """All ``.pt`` files for this kind, sorted newest-first by mtime.

        Matching rules:
          - ``kind="funnel"``: file name must start with ``model_funnel_``.
          - ``kind="log"``: file name must start with ``model_log_`` OR with
            ``model_`` (legacy single-kind layout where filenames were just
            ``model_<date>_<label>.pt`` without a kind segment) — but NOT
            with ``model_funnel_`` (those belong to the funnel store).
        """
        kind_prefix = f"model_{self._kind}_"
        funnel_prefix = f"model_{KIND_FUNNEL}_"
        infos: list[ModelVersionInfo] = []
        for path in self._dir.iterdir():
            if not (path.is_file() and path.suffix == MODEL_SUFFIX):
                continue
            name = path.name
            if name.startswith(kind_prefix):
                belongs = True
            elif self._kind == KIND_LOG and name.startswith("model_"):
                # Legacy layout: any model_*.pt that isn't a funnel artefact
                # is treated as a log model for backward-compat.
                belongs = not name.startswith(funnel_prefix)
            else:
                belongs = False
            if not belongs:
                continue
            stat = path.stat()
            infos.append(
                ModelVersionInfo(
                    name=name,
                    path=path,
                    size_bytes=stat.st_size,
                    mtime=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
                ),
            )
        infos.sort(key=lambda v: v.mtime, reverse=True)
        return infos

    # ── Current ──────────────────────────────────────────────────────────

    def current_version(self) -> str | None:
        """Return the filename pointed at by this kind's latest pointer."""
        pointer = self._resolve_latest_pointer()
        if pointer is None:
            return None
        try:
            return pointer.read_text(encoding="utf-8").strip() or None
        except OSError:
            return None


__all__ = [
    "KIND_FUNNEL",
    "KIND_LOG",
    "LATEST_FILE",
    "LEGACY_LATEST_FILE",
    "ModelVersionInfo",
    "ModelVersionStore",
]
