"""Phase 5 end-to-end: detector → correlator → email subscriber sends."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from app.detection.alert import Alert

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fakeredis.aioredis import FakeRedis
    from fastapi import FastAPI


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "phase5-key")
    monkeypatch.setenv("JWT_SECRET", "test-jwt")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "alerts@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "pwd")
    monkeypatch.setenv("EMAIL_TO", "oncall@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "hist"))
    monkeypatch.setenv("ALLOWED_IPS", "")


@pytest.fixture
async def app_running(fake_redis: FakeRedis) -> AsyncIterator[tuple[FastAPI, AsyncMock]]:
    from app.main import create_app
    from app.storage.redis_client import RedisClient

    async def _fake_connect(self: RedisClient) -> None:
        self._client = fake_redis

    smtp = AsyncMock()
    with (
        patch.object(RedisClient, "connect", autospec=True, side_effect=_fake_connect),
        patch("app.alerting.email_alerting.aiosmtplib.send", new=smtp),
    ):
        app = create_app()
        async with app.router.lifespan_context(app):
            yield app, smtp


def _alert(score: float = 0.95, service: str = "payment-service") -> Alert:
    a = Alert.from_score(
        type="log",
        service=service,
        score=score,
        description="rate spike",
        timestamp=datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC),
        sample_logs=["ERROR gateway timeout 12ms"],
    )
    assert a is not None
    return a


async def test_alert_queued_through_pipeline_triggers_email(
    app_running: tuple[FastAPI, AsyncMock],
) -> None:
    """Injecting an Alert into the detector queue should propagate through the
    correlator and result in a single email send."""
    app, smtp = app_running
    # Inject directly into the raw detector queue.
    await app.state.alert_queue_raw.put(_alert())

    # Wait up to ~3s for the chain to drain.
    for _ in range(30):
        await asyncio.sleep(0.1)
        if smtp.await_count >= 1:
            break

    assert smtp.await_count >= 1
    sent_message = smtp.await_args.args[0]
    assert "payment-service" in sent_message["Subject"]


async def test_cooldown_suppresses_second_email_for_same_service(
    app_running: tuple[FastAPI, AsyncMock],
) -> None:
    app, smtp = app_running
    await app.state.alert_queue_raw.put(_alert())
    await app.state.alert_queue_raw.put(_alert())  # same service, immediately

    for _ in range(40):
        await asyncio.sleep(0.1)
        # Both alerts processed once smtp is awaited at least once and the
        # raw queue empties.
        if app.state.alert_queue_raw.empty() and smtp.await_count >= 1:
            break

    # First alert → email; second alert → SKIPPED_COOLDOWN (no SMTP call).
    assert smtp.await_count == 1
