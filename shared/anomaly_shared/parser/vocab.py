"""Bidirectional template_id ↔ template_string and service_name ↔ service_id mappings.

Saved/loaded as JSON; reserved IDs 0 (UNK) and 1 (PAD) are never assigned to real entries.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import orjson

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Self

_logger = logging.getLogger(__name__)

UNK_ID: int = 0
PAD_ID: int = 1
_RESERVED_IDS: frozenset[int] = frozenset({UNK_ID, PAD_ID})
_FIRST_REAL_ID: int = 2


class VocabError(Exception):
    """Raised when a Vocab file is malformed or unreadable."""


class Vocab:
    """Two bidirectional vocabularies: templates and services."""

    def __init__(self) -> None:
        """Build an empty vocab with only UNK/PAD reserved."""
        self._template_to_id: dict[str, int] = {}
        self._id_to_template: dict[int, str] = {}
        self._service_to_id: dict[str, int] = {}
        self._id_to_service: dict[int, str] = {}
        self._lock = asyncio.Lock()

    # ── Templates ────────────────────────────────────────────────────────

    def add_template(self, text: str) -> int:
        """Return the integer id for ``text``; assigns a new one if absent.

        Idempotent — the same string always maps to the same id.
        """
        if not text:
            return UNK_ID
        existing = self._template_to_id.get(text)
        if existing is not None:
            return existing
        new_id = self._next_id(self._id_to_template)
        self._template_to_id[text] = new_id
        self._id_to_template[new_id] = text
        return new_id

    def template_id(self, text: str) -> int | None:
        """Return the id of ``text`` if it has been seen; else None."""
        return self._template_to_id.get(text)

    def get_template(self, idx: int) -> str | None:
        """Return the template string for ``idx`` (or None for UNK/PAD/unknown)."""
        return self._id_to_template.get(idx)

    # ── Services ─────────────────────────────────────────────────────────

    def add_service(self, name: str) -> int:
        """Return the integer id for ``name``; assigns a new one if absent."""
        if not name:
            return UNK_ID
        existing = self._service_to_id.get(name)
        if existing is not None:
            return existing
        new_id = self._next_id(self._id_to_service)
        self._service_to_id[name] = new_id
        self._id_to_service[new_id] = name
        return new_id

    def get_service(self, idx: int) -> str | None:
        """Return the service name for ``idx`` (or None for unknown)."""
        return self._id_to_service.get(idx)

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Atomically dump the vocab to ``path`` as JSON.

        Integer ids are serialized as string keys (the JSON object spec
        requires string keys); they are coerced back to int on load.
        """
        payload = {
            "templates": {str(k): v for k, v in self._id_to_template.items()},
            "services": {str(k): v for k, v in self._id_to_service.items()},
            "reserved": {"UNK": UNK_ID, "PAD": PAD_ID},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load a vocab from ``path``. Missing file → empty vocab + INFO log."""
        if not path.exists():
            _logger.info("vocab_load_missing", extra={"path": str(path)})
            return cls()
        try:
            raw = path.read_bytes()
            data = orjson.loads(raw)
        except (OSError, orjson.JSONDecodeError) as exc:
            msg = f"could not read vocab file {path}: {exc}"
            raise VocabError(msg) from exc

        if not isinstance(data, dict):
            msg = f"vocab file {path} is not a JSON object"
            raise VocabError(msg)

        vocab = cls()
        for raw_id, text in (data.get("templates") or {}).items():
            try:
                idx = int(raw_id)
            except ValueError as exc:
                msg = f"non-integer template id in {path}: {raw_id!r}"
                raise VocabError(msg) from exc
            if not isinstance(text, str):
                msg = f"non-string template at id {idx} in {path}"
                raise VocabError(msg)
            vocab._id_to_template[idx] = text
            vocab._template_to_id[text] = idx
        for raw_id, name in (data.get("services") or {}).items():
            try:
                idx = int(raw_id)
            except ValueError as exc:
                msg = f"non-integer service id in {path}: {raw_id!r}"
                raise VocabError(msg) from exc
            if not isinstance(name, str):
                msg = f"non-string service at id {idx} in {path}"
                raise VocabError(msg)
            vocab._id_to_service[idx] = name
            vocab._service_to_id[name] = idx
        return vocab

    # ── Dunders ──────────────────────────────────────────────────────────

    def __len__(self) -> int:
        """Total templates plus the two reserved IDs.

        Used for embedding sizing — embeddings must cover every assigned id.
        """
        if not self._id_to_template:
            return _FIRST_REAL_ID
        return max(self._id_to_template) + 1

    @property
    def template_count(self) -> int:
        """Number of real templates (excluding UNK/PAD)."""
        return len(self._template_to_id)

    @property
    def service_count(self) -> int:
        """Number of real services."""
        return len(self._service_to_id)

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _next_id(existing: dict[int, str]) -> int:
        """Return the next free id, skipping reserved values."""
        # Prefer max+1 (avoids re-using ids if any are removed in future).
        candidate = (max(existing) + 1) if existing else _FIRST_REAL_ID
        while candidate in _RESERVED_IDS:
            candidate += 1
        return candidate


__all__ = ["PAD_ID", "UNK_ID", "Vocab", "VocabError"]
