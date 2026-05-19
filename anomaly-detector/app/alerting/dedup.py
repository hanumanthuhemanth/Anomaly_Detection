"""Per-service email cooldown.

Prevents alert storms: after the first email for a service, additional
alerts for the same service within ``cooldown_sec`` are suppressed (the
alert still lands in Redis/SQLite and the dashboard; only the email is
skipped). Fail-open: if Redis is down we send the email rather than
risk dropping it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from redis.exceptions import RedisError

if TYPE_CHECKING:
    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

_COOLDOWN_KEY_PREFIX: str = "alert_cooldown:"


class AlertCooldown:
    """SET NX EX based cooldown gate."""

    def __init__(self, redis: RedisClient, cooldown_sec: int) -> None:
        """Wrap a shared Redis client. ``cooldown_sec`` < 1 disables dedup."""
        self._redis = redis
        self._cooldown_sec = max(0, cooldown_sec)

    async def should_send(self, service: str) -> bool:
        """Return True iff no email for ``service`` has been sent recently.

        Implementation: SET key NX EX cooldown_sec. The SET succeeds (returns
        True) only when the key didn't exist — meaning we're not in cooldown.
        Fail-open on Redis errors (returns True + logs WARNING) so we never
        silently drop a critical alert because of a transient Redis issue.
        """
        if self._cooldown_sec <= 0:
            return True
        key = f"{_COOLDOWN_KEY_PREFIX}{service}"
        try:
            return await self._redis.set(key, "1", ex=self._cooldown_sec, nx=True)
        except (RedisError, TimeoutError, RuntimeError):
            _logger.warning("alert_cooldown_redis_error_fail_open", extra={"service": service})
            return True


__all__ = ["AlertCooldown"]
