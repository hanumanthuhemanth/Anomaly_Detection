"""Drain3 template-mining wrapper with file persistence and a sync/async API.

Drain3 itself is synchronous and CPU-bound; the ``parse_async`` wrapper uses
``asyncio.to_thread`` to keep the event loop responsive when this is invoked
from an async consumer (the LogRouter).
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

from anomaly_shared.parser.vocab import UNK_ID

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from anomaly_shared.parser.vocab import Vocab

_logger = logging.getLogger(__name__)

# Drain3 configuration (tuned for general-purpose log mining).
_SIM_TH: float = 0.4
_DEPTH: int = 4
_MAX_CHILDREN: int = 100
_MAX_CLUSTERS: int = 1000
_TRUNCATE_AT: int = 10_000  # match LogEvent.MAX_MESSAGE_LENGTH

# Masking patterns to normalize variable parts (timestamps, IPs, hex, UUIDs, numbers).
_MASK_INSTRUCTIONS: tuple[tuple[str, str], ...] = (
    (r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b", "<TS>"),
    (r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b", "<UUID>"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "<IP>"),
    (r"\b0x[0-9a-fA-F]+\b", "<HEX>"),
    (r"\b\d+(?:\.\d+)?\b", "<NUM>"),
)


class Drain3Parser:
    """Wraps a Drain3 ``TemplateMiner`` with persistence and a Vocab integration."""

    def __init__(self, state_file: Path, vocab: Vocab) -> None:
        """Construct (and possibly restore) the miner.

        Args:
            state_file: Path to persist the Drain3 mining tree across restarts.
            vocab: Shared vocab that gets populated as new templates are seen.
        """
        self._state_file = state_file
        self._vocab = vocab
        self._persistence = FilePersistence(str(state_file))
        config = TemplateMinerConfig()
        config.drain_sim_th = _SIM_TH
        config.drain_depth = _DEPTH
        config.drain_max_children = _MAX_CHILDREN
        config.drain_max_clusters = _MAX_CLUSTERS
        config.snapshot_interval_minutes = 1
        self._miner: TemplateMiner = TemplateMiner(self._persistence, config)
        self._masks: tuple[tuple[re.Pattern[str], str], ...] = tuple(
            (re.compile(pattern), replacement) for pattern, replacement in _MASK_INSTRUCTIONS
        )
        self._save_lock = asyncio.Lock()

    def _normalize(self, message: str) -> str:
        """Apply mask patterns + length cap to a raw message."""
        if len(message) > _TRUNCATE_AT:
            message = message[:_TRUNCATE_AT]
        for pattern, replacement in self._masks:
            message = pattern.sub(replacement, message)
        return message

    def parse(self, message: str) -> tuple[int, str]:
        """Return ``(template_id, template_string)`` for a raw log message.

        An empty/whitespace-only message maps to UNK + ``"<empty>"``.
        """
        if not message or not message.strip():
            return UNK_ID, "<empty>"
        normalized = self._normalize(message)
        try:
            result = self._miner.add_log_message(normalized)
        except Exception:
            _logger.exception("drain3_add_log_failed")
            return UNK_ID, "<error>"
        template = str(result.get("template_mined") or normalized)
        template_id = self._vocab.add_template(template)
        return template_id, template

    async def parse_async(self, message: str) -> tuple[int, str]:
        """Async-friendly wrapper around ``parse`` (runs Drain3 on a thread)."""
        return await asyncio.to_thread(self.parse, message)

    def remine_templates(self, messages: Iterable[str]) -> int:
        """Re-feed a corpus of messages to refresh the template tree.

        Returns the number of messages processed. Called by the weekly retrain
        job (T7.5) so the template vocabulary stays current.
        """
        n = 0
        for raw in messages:
            self.parse(raw)
            n += 1
        return n

    def save(self) -> None:
        """Flush the Drain3 state to disk."""
        try:
            self._miner.save_state("manual_save")
        except Exception:
            _logger.exception("drain3_save_failed")
            raise


__all__ = ["Drain3Parser"]
