"""Redis-backed implementation of the ``BaselineStore`` protocol from shared.

Stores per-bucket ``(mean, std)`` pairs under
``baseline:{weekday}:{hour}:{event_name}`` Redis hashes. The trainer (T3.x)
will produce a seasonality dict that gets bulk-loaded into Redis here on
detector startup or via a one-shot script.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from anomaly_shared.parser.feature_engine import BaselineStore

if TYPE_CHECKING:
    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

_KEY_FMT: str = "baseline:{weekday}:{hour}:{event}"
_MEAN_FIELD: bytes = b"mean"
_STD_FIELD: bytes = b"std"


def baseline_key(weekday: int, hour: int, event: str) -> str:
    """Build the canonical Redis key for a (weekday, hour, event) bucket."""
    return _KEY_FMT.format(weekday=weekday, hour=hour, event=event)


class RedisBaselineStore(BaselineStore):
    """Concrete ``BaselineStore`` backed by Redis hashes."""

    def __init__(self, redis: RedisClient) -> None:
        """Wrap a shared RedisClient (does not own its connection lifecycle)."""
        self._redis = redis

    async def get(self, weekday: int, hour: int, event: str) -> tuple[float, float]:
        """Return ``(mean, std)`` for the bucket, or ``(0.0, 0.0)`` if absent."""
        key = baseline_key(weekday, hour, event)
        try:
            fields = await self._redis.hgetall(key)
        except Exception:
            _logger.exception("baseline_get_failed", extra={"key": key})
            return 0.0, 0.0
        if not fields:
            return 0.0, 0.0
        mean_raw = fields.get(_MEAN_FIELD, b"0")
        std_raw = fields.get(_STD_FIELD, b"0")
        try:
            mean = float(mean_raw)
            std = float(std_raw)
        except (TypeError, ValueError):
            _logger.warning(
                "baseline_corrupt_value",
                extra={"key": key, "mean_raw": str(mean_raw), "std_raw": str(std_raw)},
            )
            return 0.0, 0.0
        return mean, std

    async def set_bucket(
        self,
        weekday: int,
        hour: int,
        event: str,
        mean: float,
        std: float,
    ) -> None:
        """Write ``(mean, std)`` for a single bucket atomically."""
        if mean < 0 or std < 0:
            msg = "mean and std must be non-negative"
            raise ValueError(msg)
        key = baseline_key(weekday, hour, event)
        await self._redis.hset(
            key,
            {
                _MEAN_FIELD: str(mean),
                _STD_FIELD: str(std),
            },
        )

    async def seed_from_dict(
        self,
        seasonality: dict[tuple[int, int, str], tuple[float, float]],
    ) -> int:
        """Bulk-load a baseline dict (as produced by the trainer) into Redis.

        Returns the number of buckets written. Uses a single pipeline so the
        whole seasonality file lands atomically with one round-trip per batch.
        """
        if not seasonality:
            return 0
        written = 0
        async with self._redis.pipeline() as pipe:
            for (weekday, hour, event), (mean, std) in seasonality.items():
                if mean < 0 or std < 0:
                    _logger.warning(
                        "baseline_seed_negative_value_skipped",
                        extra={"weekday": weekday, "hour": hour, "event": event},
                    )
                    continue
                pipe.hset(
                    baseline_key(weekday, hour, event),
                    mapping={
                        _MEAN_FIELD: str(mean),
                        _STD_FIELD: str(std),
                    },
                )
                written += 1
        return written


__all__ = ["RedisBaselineStore", "baseline_key"]
