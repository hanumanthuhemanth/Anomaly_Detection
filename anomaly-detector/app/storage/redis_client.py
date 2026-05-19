"""Async Redis client wrapper used across the application.

One connection pool per process. Every operation has an explicit timeout
and surfaces RedisError on failure (never swallowed). Callers handle the
error explicitly.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import redis.asyncio as aioredis
from redis.exceptions import RedisError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from redis.asyncio.client import Pipeline

_logger = logging.getLogger(__name__)

# Sentinel returned by xread when no new entries arrive within the block timeout.
XREAD_TYPE = list[tuple[bytes, list[tuple[bytes, dict[bytes, bytes]]]]]


class RedisClient:
    """Thin wrapper around redis.asyncio with explicit timeouts and a shared pool."""

    def __init__(
        self,
        url: str,
        max_connections: int = 50,
        timeout_sec: float = 5.0,
    ) -> None:
        """Construct the wrapper. Call connect() before issuing any operation."""
        self._url = url
        self._timeout_sec = timeout_sec
        self._pool = aioredis.ConnectionPool.from_url(
            url,
            max_connections=max_connections,
            decode_responses=False,
            socket_timeout=timeout_sec,
            socket_connect_timeout=timeout_sec,
        )
        self._client: aioredis.Redis | None = None

    async def connect(self) -> None:
        """Open the connection and verify reachability with a PING."""
        self._client = aioredis.Redis(connection_pool=self._pool)
        try:
            await asyncio.wait_for(self._client.ping(), timeout=self._timeout_sec)
        except (TimeoutError, RedisError):
            _logger.exception("redis_connect_failed", extra={"url": self._url})
            raise

    async def close(self) -> None:
        """Close the client and release pool connections."""
        if self._client is not None:
            try:
                await self._client.aclose()
            except RedisError:
                _logger.exception("redis_close_error")
            finally:
                self._client = None
        await self._pool.aclose()

    @property
    def client(self) -> aioredis.Redis:
        """Return the active client; raises if connect() hasn't been called."""
        if self._client is None:
            msg = "RedisClient.connect() must be called before use"
            raise RuntimeError(msg)
        return self._client

    async def ping(self) -> bool:
        """Return True iff Redis responds within the timeout; False on any error."""
        if self._client is None:
            return False
        try:
            return bool(await asyncio.wait_for(self._client.ping(), timeout=self._timeout_sec))
        except (TimeoutError, RedisError):
            return False

    async def xadd(
        self,
        stream: str,
        fields: dict[str | bytes, str | int | float | bytes],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> bytes:
        """Append an entry to a Redis stream, optionally trimming to maxlen."""
        result = await asyncio.wait_for(
            cast(
                "Any",
                self.client.xadd(
                    stream,
                    cast("Any", fields),
                    maxlen=maxlen,
                    approximate=approximate,
                ),
            ),
            timeout=self._timeout_sec,
        )
        return cast("bytes", result)

    async def xread(
        self,
        streams: dict[str, str | bytes],
        count: int = 100,
        block_ms: int = 5000,
    ) -> XREAD_TYPE:
        """Block-read from one or more streams.

        Block timeout (block_ms) is enforced by Redis itself; the outer
        asyncio.wait_for gives us a hard ceiling slightly higher than block_ms.
        """
        outer_timeout = max(block_ms / 1000.0 + self._timeout_sec, self._timeout_sec)
        try:
            result = await asyncio.wait_for(
                cast("Any", self.client.xread(cast("Any", streams), count=count, block=block_ms)),
                timeout=outer_timeout,
            )
        except TimeoutError:
            return []
        if result is None:
            return []
        return cast("XREAD_TYPE", result)

    async def xlen(self, stream: str) -> int:
        """Return the number of entries in a stream."""
        return int(
            await asyncio.wait_for(self.client.xlen(stream), timeout=self._timeout_sec),
        )

    async def xrange(
        self,
        stream: str,
        min_id: str = "-",
        max_id: str = "+",
        count: int | None = None,
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        """Range-read a stream by id (or millisecond timestamp + '-seq')."""
        result = await asyncio.wait_for(
            cast("Any", self.client.xrange(stream, min=min_id, max=max_id, count=count)),
            timeout=self._timeout_sec,
        )
        if result is None:
            return []
        return cast("list[tuple[bytes, dict[bytes, bytes]]]", result)

    async def expire(self, key: str, ttl_sec: int) -> bool:
        """Set a TTL on a key. Returns True iff the key existed and TTL was set."""
        return bool(
            await asyncio.wait_for(
                self.client.expire(key, ttl_sec),
                timeout=self._timeout_sec,
            ),
        )

    async def get(self, key: str) -> bytes | None:
        """Read a single key. Returns None when absent."""
        result = await asyncio.wait_for(
            cast("Any", self.client.get(key)),
            timeout=self._timeout_sec,
        )
        return cast("bytes | None", result)

    async def set(
        self,
        key: str,
        value: str | float | bytes,
        *,
        ex: int | None = None,
        nx: bool = False,
    ) -> bool:
        """Write a key. Returns True iff the write happened (False if NX+already-set)."""
        result = await asyncio.wait_for(
            self.client.set(key, value, ex=ex, nx=nx),
            timeout=self._timeout_sec,
        )
        return bool(result)

    async def delete(self, *keys: str) -> int:
        """Delete one or more keys; returns the count actually removed."""
        if not keys:
            return 0
        return int(
            await asyncio.wait_for(
                self.client.delete(*keys),
                timeout=self._timeout_sec,
            ),
        )

    async def hset(
        self,
        key: str,
        mapping: dict[str | bytes, str | int | float | bytes],
    ) -> int:
        """Set one or more hash fields atomically."""
        if not mapping:
            return 0
        return int(
            await asyncio.wait_for(
                self.client.hset(key, mapping=mapping),  # type: ignore[arg-type]
                timeout=self._timeout_sec,
            ),
        )

    async def hget(self, key: str, field: str) -> bytes | None:
        """Read a single hash field. Returns None when absent."""
        result = await asyncio.wait_for(
            cast("Any", self.client.hget(key, field)),
            timeout=self._timeout_sec,
        )
        return cast("bytes | None", result)

    async def hgetall(self, key: str) -> dict[bytes, bytes]:
        """Read all fields of a hash."""
        result = await asyncio.wait_for(
            cast("Any", self.client.hgetall(key)),
            timeout=self._timeout_sec,
        )
        return cast("dict[bytes, bytes]", result)

    async def zadd(self, key: str, mapping: dict[str | bytes, float]) -> int:
        """Add one or more (member, score) pairs to a sorted set."""
        if not mapping:
            return 0
        return int(
            await asyncio.wait_for(
                cast("Any", self.client.zadd(key, mapping=cast("Any", mapping))),
                timeout=self._timeout_sec,
            ),
        )

    async def zrange(
        self,
        key: str,
        start: int,
        end: int,
        *,
        desc: bool = False,
        withscores: bool = False,
    ) -> list[Any]:
        """Range query over a sorted set."""
        result = await asyncio.wait_for(
            self.client.zrange(key, start, end, desc=desc, withscores=withscores),
            timeout=self._timeout_sec,
        )
        return list(result) if result is not None else []

    async def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        """Remove members in a score range (inclusive)."""
        return int(
            await asyncio.wait_for(
                self.client.zremrangebyscore(key, min_score, max_score),
                timeout=self._timeout_sec,
            ),
        )

    @asynccontextmanager
    async def pipeline(self) -> AsyncIterator[Pipeline]:
        """Context manager yielding a redis pipeline that auto-executes on __aexit__.

        Use for bulk operations to avoid round-trip-per-call overhead.
        """
        pipe = self.client.pipeline(transaction=False)
        try:
            yield pipe
            # Caller is expected to have queued ops; final execute happens here.
            await asyncio.wait_for(pipe.execute(), timeout=self._timeout_sec)
        finally:
            reset_fn = cast("Any", pipe.reset)
            await reset_fn()


__all__ = ["XREAD_TYPE", "RedisClient"]
