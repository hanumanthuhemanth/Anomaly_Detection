"""Tests for EmailAlerter — rendering, severity routing, dedup, retry."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import aiosmtplib
import pytest

from app.alerting.dedup import AlertCooldown
from app.alerting.email_alerting import EmailAlerter, EmailResult
from app.detection.alert import Alert
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("JWT_SECRET", "j")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "$2b$12$x" * 4)
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "alerts@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "pwd")
    monkeypatch.setenv("EMAIL_TO", "oncall@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "l"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "a.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "h"))
    monkeypatch.setenv("ALLOWED_IPS", "")


def _alert(score: float = 0.95, *, alert_type: str = "log") -> Alert:
    a = Alert.from_score(
        type=alert_type,  # type: ignore[arg-type]
        service="payment-service",
        score=score,
        description="rate spike",
        timestamp=datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC),
        sample_logs=["ERROR gateway timeout 12ms"],
        funnel_breakdown={"page_view": 1000.0, "purchase": 100.0} if alert_type == "funnel" else None,
    )
    assert a is not None
    return a


async def test_high_alert_renders_and_sends(fake_redis: FakeRedis) -> None:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=600)
    alerter = EmailAlerter(get_settings(), cooldown)
    with patch("app.alerting.email_alerting.aiosmtplib.send", new=AsyncMock()) as smtp_send:
        result = await alerter.send(_alert())
    assert result == EmailResult.SENT
    smtp_send.assert_awaited_once()
    args, _kwargs = smtp_send.await_args
    sent_message = args[0]
    assert "[HIGH]" in sent_message["Subject"]
    assert "payment-service" in sent_message["Subject"]
    # The rendered HTML alternative is present.
    assert sent_message.get_content_type() == "multipart/alternative"


async def test_low_alert_skipped(fake_redis: FakeRedis) -> None:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=600)
    alerter = EmailAlerter(get_settings(), cooldown)
    low_alert = _alert(score=0.65)
    assert low_alert.severity == "LOW"
    with patch("app.alerting.email_alerting.aiosmtplib.send", new=AsyncMock()) as smtp_send:
        result = await alerter.send(low_alert)
    assert result == EmailResult.SKIPPED_LOW
    smtp_send.assert_not_awaited()


async def test_cooldown_blocks_second_send(fake_redis: FakeRedis) -> None:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=600)
    alerter = EmailAlerter(get_settings(), cooldown)
    with patch("app.alerting.email_alerting.aiosmtplib.send", new=AsyncMock()):
        first = await alerter.send(_alert())
        second = await alerter.send(_alert())
    assert first == EmailResult.SENT
    assert second == EmailResult.SKIPPED_COOLDOWN


async def test_funnel_alert_uses_funnel_template(fake_redis: FakeRedis) -> None:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=0)  # disabled for test
    alerter = EmailAlerter(get_settings(), cooldown)
    with patch("app.alerting.email_alerting.aiosmtplib.send", new=AsyncMock()) as smtp_send:
        result = await alerter.send(_alert(alert_type="funnel"))
    assert result == EmailResult.SENT
    sent_message = smtp_send.await_args.args[0]
    # The funnel template renders the funnel_breakdown table.
    html_part = next(
        part.get_content() for part in sent_message.iter_parts() if part.get_content_type() == "text/html"
    )
    assert "Funnel breakdown" in html_part
    assert "page_view" in html_part


async def test_smtp_retries_then_fails(fake_redis: FakeRedis) -> None:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=0)
    alerter = EmailAlerter(get_settings(), cooldown)
    with patch(
        "app.alerting.email_alerting.aiosmtplib.send",
        new=AsyncMock(side_effect=aiosmtplib.errors.SMTPException("auth failed")),
    ) as smtp_send:
        result = await alerter.send(_alert())
    assert result == EmailResult.FAILED
    # 3 attempts per RETRY_ATTEMPTS.
    assert smtp_send.await_count == 3


async def test_smtp_retry_succeeds_on_second_attempt(fake_redis: FakeRedis) -> None:
    from app.config import get_settings

    cooldown = AlertCooldown(_wrap(fake_redis), cooldown_sec=0)
    alerter = EmailAlerter(get_settings(), cooldown)
    side_effects = [aiosmtplib.errors.SMTPException("transient"), None]
    with patch(
        "app.alerting.email_alerting.aiosmtplib.send",
        new=AsyncMock(side_effect=side_effects),
    ) as smtp_send:
        result = await alerter.send(_alert())
    assert result == EmailResult.SENT
    assert smtp_send.await_count == 2
