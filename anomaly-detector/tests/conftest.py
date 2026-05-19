"""Top-level pytest configuration and shared fixtures for anomaly-detector tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


@pytest.fixture(autouse=True)
def _deterministic_seeds() -> None:
    """Seed Python, NumPy, and torch RNGs for reproducible tests."""
    import random

    import numpy as np
    import torch

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


@pytest.fixture
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    """Use the default event loop policy for asyncio tests."""
    return asyncio.DefaultEventLoopPolicy()


@pytest.fixture
async def fake_redis() -> AsyncIterator[FakeRedis]:
    """Provide a clean fakeredis async client per test."""
    from fakeredis import aioredis as fakeredis_aioredis

    client = fakeredis_aioredis.FakeRedis(decode_responses=False)
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
def env_overrides(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Apply the minimum env vars required for app/config.py to load."""
    monkeypatch.setenv("API_KEY", "test-api-key-32-hex-chars-AAAAAAAAAAAAAAAAA")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "$2b$12$placeholderhashforunittests0000000000000000000000")
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "alerts@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "test")
    monkeypatch.setenv("EMAIL_TO", "oncall@example.test")
    monkeypatch.setenv("MODEL_DIR", "/tmp/anomaly-test/models")
    monkeypatch.setenv("LOG_BUFFER_DIR", "/tmp/anomaly-test/logs")
    monkeypatch.setenv("ALERT_DB_PATH", "/tmp/anomaly-test/alerts.db")
    monkeypatch.setenv("HISTORY_DIR", "/tmp/anomaly-test/history")
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")
    yield
