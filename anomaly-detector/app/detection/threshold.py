"""Dynamic anomaly threshold computed from recent scores.

Detectors record every score they produce into a Redis sorted set; once an
hour, ``refresh()`` prunes old scores, computes ``mean + alpha*std`` over the
remaining ones, and caches the value. Falls back to the static threshold
from settings when fewer than ``MIN_SAMPLES`` scores exist.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

MIN_SAMPLES: int = 30
SCORES_KEY_PREFIX: str = "scores:"
DEFAULT_REFRESH_INTERVAL_SEC: float = 3600.0


class DynamicThreshold:
    """Maintains a per-stream (log / funnel) dynamic anomaly threshold."""

    def __init__(
        self,
        redis: RedisClient,
        stream: str,
        *,
        window_days: int,
        alpha_std: float = 3.0,
        default: float,
    ) -> None:
        """Initialise the threshold cache with the static default."""
        self._redis = redis
        self._key = f"{SCORES_KEY_PREFIX}{stream}"
        self._window_days = max(1, window_days)
        self._alpha = alpha_std
        self._default = default
        self._cached = default
        self._lock = asyncio.Lock()

    def current(self) -> float:
        """Return the most recently computed (cached) threshold."""
        return self._cached

    async def latest(self) -> float | None:
        """Return the score from the most recent ``record`` call, or None when empty.

        Reads the highest-scored member from the underlying ZSET.
        """
        try:
            raw = await self._redis.zrange(self._key, -1, -1)
        except Exception:
            _logger.exception("threshold_latest_read_failed", extra={"key": self._key})
            return None
        if not raw:
            return None
        token = raw[0].decode() if isinstance(raw[0], bytes) else str(raw[0])
        parts = token.rsplit(":", 1)
        if len(parts) != 2:  # noqa: PLR2004
            return None
        try:
            return float(parts[1])
        except ValueError:
            return None

    async def record(self, score: float) -> None:
        """Append a score to the ZSET keyed by current epoch seconds."""
        if not 0.0 <= score <= 1.0:
            return  # ignore out-of-range observations defensively
        now = time.time()
        await self._redis.zadd(self._key, {f"{now}:{score:.6f}": now})

    async def refresh(self) -> float:
        """Prune old scores, recompute the threshold, and update the cache.

        Returns the new (cached) threshold value.
        """
        async with self._lock:
            cutoff = time.time() - self._window_days * 86400
            try:
                await self._redis.zremrangebyscore(self._key, 0, cutoff)
                members = await self._redis.zrange(self._key, 0, -1)
            except Exception:
                _logger.exception("threshold_refresh_failed", extra={"key": self._key})
                return self._cached

            scores: list[float] = []
            for raw in members:
                token = raw.decode() if isinstance(raw, bytes) else str(raw)
                # member format: "<epoch>:<score>"
                parts = token.rsplit(":", 1)
                if len(parts) != 2:  # noqa: PLR2004
                    continue
                try:
                    scores.append(float(parts[1]))
                except ValueError:
                    continue

            if len(scores) < MIN_SAMPLES:
                self._cached = self._default
                _logger.info(
                    "threshold_using_default",
                    extra={"key": self._key, "samples": len(scores)},
                )
                return self._cached

            arr = np.asarray(scores, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0  # noqa: PLR2004
            new_threshold = float(np.clip(mean + self._alpha * std, 0.5, 0.99))
            self._cached = new_threshold
            _logger.info(
                "threshold_refreshed",
                extra={
                    "key": self._key,
                    "samples": len(scores),
                    "mean": mean,
                    "std": std,
                    "new_threshold": new_threshold,
                },
            )
            return new_threshold


__all__ = ["DEFAULT_REFRESH_INTERVAL_SEC", "MIN_SAMPLES", "SCORES_KEY_PREFIX", "DynamicThreshold"]
