"""Tests for the reusable retry decorators."""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiosmtplib
import pytest
from redis.exceptions import RedisError

from app.utils.retry import retry_redis, retry_smtp


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "test-api-key-32-hex-chars-AAAAAAAAAAAAAAAAA")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "u")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")
    monkeypatch.setenv("EMAIL_TO", "to@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "hist"))
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("RETRY_INITIAL_WAIT_SEC", "0.01")
    monkeypatch.setenv("RETRY_MAX_WAIT_SEC", "0.05")


async def test_redis_retry_succeeds_on_third_attempt() -> None:
    calls: list[int] = []

    @retry_redis()
    async def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise RedisError
        return "ok"

    assert await flaky() == "ok"
    assert len(calls) == 3


async def test_redis_retry_gives_up_after_max_attempts() -> None:
    calls: list[int] = []

    @retry_redis()
    async def always_fails() -> str:
        calls.append(1)
        raise RedisError

    with pytest.raises(RedisError):
        await always_fails()
    assert len(calls) == 3  # matches RETRY_MAX_ATTEMPTS


async def test_redis_retry_passes_through_unrelated_exceptions() -> None:
    @retry_redis()
    async def explode() -> str:
        msg = "unrelated"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="unrelated"):
        await explode()


async def test_redis_retry_handles_timeout() -> None:
    attempts = [0]

    @retry_redis()
    async def slow() -> str:
        attempts[0] += 1
        if attempts[0] < 2:
            raise TimeoutError
        return "done"

    assert await slow() == "done"
    assert attempts[0] == 2


async def test_smtp_retry_retries_smtp_exception() -> None:
    attempts = [0]

    @retry_smtp()
    async def flaky() -> str:
        attempts[0] += 1
        if attempts[0] < 2:
            msg = "temporary"
            raise aiosmtplib.errors.SMTPException(msg)
        return "ok"

    assert await flaky() == "ok"
    assert attempts[0] == 2


async def test_smtp_retry_oserror() -> None:
    attempts = [0]

    @retry_smtp()
    async def flaky() -> str:
        attempts[0] += 1
        if attempts[0] < 3:
            raise OSError
        return "ok"

    assert await flaky() == "ok"
    assert attempts[0] == 3


async def test_smtp_retry_does_not_retry_value_error() -> None:
    attempts = [0]

    @retry_smtp()
    async def explode() -> str:
        attempts[0] += 1
        msg = "boom"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="boom"):
        await explode()
    assert attempts[0] == 1


async def test_decorator_preserves_function_name() -> None:
    @retry_redis()
    async def my_name() -> str:
        return "x"

    assert my_name.__name__ == "my_name"


async def test_decorator_with_args() -> None:
    @retry_redis()
    async def add(a: int, b: int) -> int:
        return a + b

    assert await add(2, 3) == 5


async def test_async_timeout_alias_class_caught() -> None:
    """asyncio.TimeoutError is now an alias of builtin TimeoutError — both work."""
    attempts = [0]

    @retry_redis()
    async def flaky() -> str:
        attempts[0] += 1
        if attempts[0] < 2:
            # Use the asyncio alias to exercise the import path.
            raise asyncio.TimeoutError  # noqa: UP041
        return "ok"

    assert await flaky() == "ok"
    assert attempts[0] == 2
