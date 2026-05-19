"""Background consumer that fans out ``raw-logs`` into system-logs and funnel-events streams.

Reads with XREAD BLOCK from ``raw-logs``, classifies each event by level + event_name,
optionally enriches each entry with a Drain3 ``template_id``, and re-publishes to
one or both downstream streams. Wraps the main loop in a try/except + backoff so
it never silently dies.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Iterable

    from anomaly_shared.parser.drain3_parser import Drain3Parser

    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

RAW_STREAM: str = "raw-logs"
SYSTEM_STREAM: str = "stream:system-logs"
FUNNEL_STREAM: str = "stream:funnel-events"
SYSTEM_STREAM_MAXLEN: int = 500_000
FUNNEL_STREAM_MAXLEN: int = 500_000

_SYSTEM_LEVELS: frozenset[bytes] = frozenset({b"ERROR", b"WARN", b"CRITICAL"})
# Short block so we can react to stop()/cancellation quickly without burning CPU.
_BLOCK_MS: int = 500
_BATCH_COUNT: int = 100
_BACKOFF_SEC: float = 1.0


class LogRouter:
    """Async consumer routing raw-logs to downstream classified streams."""

    def __init__(
        self,
        redis: RedisClient,
        funnel_events: Iterable[str],
        *,
        start_id: str = "$",
        parser: Drain3Parser | None = None,
        save_every: int = 1000,
    ) -> None:
        """Construct the router.

        Args:
            redis: Shared async Redis client.
            funnel_events: Allowed event_name values for the funnel-events stream.
            start_id: Initial XREAD position. ``$`` reads only new events;
                ``0`` reads from the beginning of the stream.
            parser: Optional Drain3Parser; if provided, each event's message
                is parsed and a ``template_id`` field is added to the downstream
                fan-out payload. When None, the router skips parsing (no field
                is added; downstream consumers default to UNK).
            save_every: Persist the Drain3 state after every N parsed events.
        """
        self._redis = redis
        self._funnel_events: frozenset[bytes] = frozenset(e.encode() for e in funnel_events)
        self._last_id: str = start_id
        self._stopped = asyncio.Event()
        self._parser = parser
        self._save_every = max(1, save_every)
        self._parsed_since_save = 0

    async def stop(self) -> None:
        """Signal the run loop to exit at the next iteration."""
        self._stopped.set()

    async def run(self) -> None:
        """Main consumer loop. Restarts on any exception after a short backoff."""
        _logger.info("log_router_started", extra={"start_id": self._last_id})
        while not self._stopped.is_set():
            try:
                await self._iteration()
            except asyncio.CancelledError:
                _logger.info("log_router_cancelled")
                raise
            except Exception:
                _logger.exception("log_router_iteration_failed")
                await asyncio.sleep(_BACKOFF_SEC)
        _logger.info("log_router_stopped")

    async def _iteration(self) -> None:
        """One pass: read up to batch_count events, route each, advance last_id."""
        entries = await self._redis.xread(
            {RAW_STREAM: self._last_id},
            count=_BATCH_COUNT,
            block_ms=_BLOCK_MS,
        )
        if not entries:
            return
        # XREAD returns [(stream_name, [(id, {fields}), ...]), ...]
        for stream_bytes, items in entries:
            if stream_bytes != RAW_STREAM.encode():
                continue
            await self._fanout(items)
            # Advance read pointer to the last id of this batch.
            self._last_id = items[-1][0].decode()

    async def _fanout(self, items: list[tuple[bytes, dict[bytes, bytes]]]) -> None:
        """Re-publish each event to system and/or funnel streams in one pipeline."""
        # If a parser is configured, parse messages BEFORE entering the pipeline
        # so we can include the template_id in the enriched payload. Parsing is
        # done sequentially per batch to avoid contention on the Drain3 tree;
        # at batch size 100 + ~1ms/parse this is well under our latency budget.
        enriched: list[tuple[bytes, dict[bytes | str, bytes | str]]] = []
        for entry_id, fields in items:
            if not fields:
                _logger.warning(
                    "log_router_empty_entry",
                    extra={"entry_id": entry_id.decode(errors="replace")},
                )
                continue
            # Widen the value type to allow str template_id alongside bytes fields.
            payload: dict[bytes | str, bytes | str] = cast(
                "dict[bytes | str, bytes | str]",
                dict(fields),
            )
            if self._parser is not None:
                raw_message = fields.get(b"message", b"")
                try:
                    template_id, _template = await self._parser.parse_async(
                        raw_message.decode("utf-8", errors="replace"),
                    )
                except Exception:
                    _logger.exception("log_router_parse_failed")
                    template_id = 0  # UNK
                payload[b"template_id"] = str(template_id).encode()
                self._parsed_since_save += 1
            enriched.append((entry_id, payload))

        if self._parser is not None and self._parsed_since_save >= self._save_every:
            try:
                self._parser.save()
            except Exception:
                _logger.exception("log_router_parser_save_failed")
            finally:
                self._parsed_since_save = 0

        async with self._redis.pipeline() as pipe:
            for _entry_id, payload in enriched:
                level = payload.get(b"level", b"INFO")
                event_name = payload.get(b"event_name", b"")
                if level in _SYSTEM_LEVELS:
                    cast("Any", pipe.xadd)(
                        SYSTEM_STREAM,
                        payload,
                        maxlen=SYSTEM_STREAM_MAXLEN,
                        approximate=True,
                    )
                if event_name and event_name in self._funnel_events:
                    cast("Any", pipe.xadd)(
                        FUNNEL_STREAM,
                        payload,
                        maxlen=FUNNEL_STREAM_MAXLEN,
                        approximate=True,
                    )


__all__ = [
    "FUNNEL_STREAM",
    "FUNNEL_STREAM_MAXLEN",
    "RAW_STREAM",
    "SYSTEM_STREAM",
    "SYSTEM_STREAM_MAXLEN",
    "LogRouter",
]
