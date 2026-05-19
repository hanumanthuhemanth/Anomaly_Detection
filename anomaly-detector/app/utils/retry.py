"""Reusable async retry decorators for transient external failures.

The two helpers wrap tenacity's ``AsyncRetrying`` with exception sets
appropriate to each external boundary:

* :func:`retry_redis` — Redis client + asyncio.TimeoutError + OSError
* :func:`retry_smtp`  — aiosmtplib's exception base + TimeoutError + OSError

Both honor ``Settings.retry_max_attempts`` /
``Settings.retry_initial_wait_sec`` / ``Settings.retry_max_wait_sec`` so
operators can tune backoff without touching code.

Use as:

    @retry_redis()
    async def fetch(...):
        ...

A bare call (no arg) uses default settings; pass a Settings instance to
override.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import aiosmtplib
from redis.exceptions import RedisError
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

_REDIS_EXCEPTIONS: tuple[type[BaseException], ...] = (
    RedisError,
    asyncio.TimeoutError,
    OSError,
)

_SMTP_EXCEPTIONS: tuple[type[BaseException], ...] = (
    aiosmtplib.errors.SMTPException,
    asyncio.TimeoutError,
    OSError,
)


def _make_retrying(
    settings: Settings | None,
    exception_types: tuple[type[BaseException], ...],
) -> AsyncRetrying:
    s = settings if settings is not None else get_settings()
    return AsyncRetrying(
        stop=stop_after_attempt(s.retry_max_attempts),
        wait=wait_exponential(
            multiplier=s.retry_initial_wait_sec,
            max=s.retry_max_wait_sec,
        ),
        retry=retry_if_exception_type(exception_types),
        reraise=True,
    )


def retry_redis(
    settings: Settings | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Decorator: retry on Redis / asyncio.TimeoutError / OSError."""

    def _decorator(func: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(func)
        async def _wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            retrying = _make_retrying(settings, _REDIS_EXCEPTIONS)
            return await _drive(retrying, func, args, kwargs)

        return _wrapper

    return _decorator


def retry_smtp(
    settings: Settings | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Decorator: retry on aiosmtplib SMTPException / asyncio.TimeoutError / OSError."""

    def _decorator(func: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(func)
        async def _wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            retrying = _make_retrying(settings, _SMTP_EXCEPTIONS)
            return await _drive(retrying, func, args, kwargs)

        return _wrapper

    return _decorator


async def _drive(
    retrying: AsyncRetrying,
    func: Callable[P, Awaitable[R]],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> R:
    """Walk the AsyncRetrying iterator; surface the last exception cleanly."""
    try:
        async for attempt in retrying:
            with attempt:
                return await func(*args, **kwargs)
    except RetryError as exc:
        last = exc.last_attempt.exception()
        if last is not None:
            raise last from exc
        raise
    msg = "tenacity AsyncRetrying exited without producing a result"
    raise RuntimeError(msg)


__all__ = ["retry_redis", "retry_smtp"]
