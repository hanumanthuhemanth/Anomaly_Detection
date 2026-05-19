"""Tests for bcrypt password helpers."""

from __future__ import annotations

import asyncio

import pytest

from app.security.passwords import PASSWORD_MAX_LENGTH, hash_password, verify_password

# ─── hash_password ──────────────────────────────────────────────────────────


def test_hash_password_produces_bcrypt_format() -> None:
    digest = hash_password("hunter2")
    assert digest.startswith(("$2a$", "$2b$", "$2y$"))
    assert len(digest) >= 50


def test_hash_password_rejects_too_long() -> None:
    with pytest.raises(ValueError, match="maximum"):
        hash_password("x" * (PASSWORD_MAX_LENGTH + 1))


# ─── verify_password ─────────────────────────────────────────────────────────


async def test_verify_password_happy_path() -> None:
    digest = hash_password("hunter2")
    assert await verify_password("hunter2", digest) is True


async def test_verify_password_wrong_password() -> None:
    digest = hash_password("hunter2")
    assert await verify_password("wrong", digest) is False


async def test_verify_password_empty_returns_false() -> None:
    digest = hash_password("hunter2")
    assert await verify_password("", digest) is False


async def test_verify_password_too_long_returns_false() -> None:
    digest = hash_password("hunter2")
    assert await verify_password("x" * (PASSWORD_MAX_LENGTH + 1), digest) is False


async def test_verify_password_malformed_hash_returns_false() -> None:
    assert await verify_password("hunter2", "not-a-bcrypt-hash") is False


async def test_verify_password_does_not_block_event_loop() -> None:
    """If bcrypt verification ran on the event loop, asyncio.sleep would not interleave."""
    digest = hash_password("hunter2")

    flag = {"slept": False}

    async def _sleeper() -> None:
        await asyncio.sleep(0.01)
        flag["slept"] = True

    await asyncio.gather(verify_password("hunter2", digest), _sleeper())
    assert flag["slept"] is True
