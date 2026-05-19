"""SMTP-based email alerter for high-severity anomalies.

Templates HTML emails via Jinja2, sends via aiosmtplib with bounded retries.
Severity routing skips LOW alerts (dashboard-only). Per-service cooldown
prevents alert storms.
"""

from __future__ import annotations

import logging
from email.message import EmailMessage
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import aiosmtplib
from jinja2 import Environment, FileSystemLoader, select_autoescape
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

if TYPE_CHECKING:
    from app.alerting.dedup import AlertCooldown
    from app.config import Settings
    from app.detection.alert import Alert

_logger = logging.getLogger(__name__)

TEMPLATE_DIR: Path = Path(__file__).parent / "templates"
LOG_TEMPLATE: str = "alert_log.html.j2"
FUNNEL_TEMPLATE: str = "alert_funnel.html.j2"
SUBJECT_FMT: str = "🚨 [{severity}] Anomaly — {service} — {when}"

RETRY_ATTEMPTS: int = 3
RETRY_BASE_WAIT_SEC: float = 1.0
RETRY_MAX_WAIT_SEC: float = 10.0
SMTP_TIMEOUT_SEC: float = 15.0


class EmailResult(StrEnum):
    """Outcome of an attempted email send."""

    SENT = "sent"
    SKIPPED_LOW = "skipped_low"
    SKIPPED_COOLDOWN = "skipped_cooldown"
    FAILED = "failed"


class EmailAlerter:
    """Renders + sends a single email per Alert (subject to severity + dedup)."""

    def __init__(
        self,
        settings: Settings,
        cooldown: AlertCooldown,
        *,
        dashboard_url: str | None = None,
    ) -> None:
        """Build the Jinja env + cache the SMTP settings."""
        self._settings = settings
        self._cooldown = cooldown
        self._dashboard_url = dashboard_url or "https://localhost"
        self._jinja = Environment(
            loader=FileSystemLoader(str(TEMPLATE_DIR)),
            autoescape=select_autoescape(["html", "j2"]),
            keep_trailing_newline=False,
        )

    async def send(self, alert: Alert) -> EmailResult:
        """Render + dispatch an email for ``alert``. Returns the outcome enum."""
        if alert.severity == "LOW":
            return EmailResult.SKIPPED_LOW
        if not await self._cooldown.should_send(alert.service):
            _logger.info(
                "email_alert_cooldown_skip",
                extra={"alert_id": str(alert.id), "service": alert.service},
            )
            return EmailResult.SKIPPED_COOLDOWN

        try:
            message = self._build_message(alert)
        except Exception:
            _logger.exception("email_alert_render_failed", extra={"alert_id": str(alert.id)})
            return EmailResult.FAILED

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(RETRY_ATTEMPTS),
                wait=wait_exponential(
                    multiplier=RETRY_BASE_WAIT_SEC,
                    max=RETRY_MAX_WAIT_SEC,
                ),
                retry=retry_if_exception_type(
                    (aiosmtplib.errors.SMTPException, TimeoutError, OSError),
                ),
                reraise=True,
            ):
                with attempt:
                    await self._send_smtp(message)
        except (aiosmtplib.errors.SMTPException, TimeoutError, OSError, RetryError):
            _logger.exception("email_alert_send_failed_after_retries",
                              extra={"alert_id": str(alert.id), "service": alert.service})
            return EmailResult.FAILED

        _logger.info(
            "email_alert_sent",
            extra={"alert_id": str(alert.id), "service": alert.service,
                   "severity": alert.severity},
        )
        return EmailResult.SENT

    # ── Rendering ────────────────────────────────────────────────────────

    def _build_message(self, alert: Alert) -> EmailMessage:
        template_name = FUNNEL_TEMPLATE if alert.type in {"funnel", "correlated"} else LOG_TEMPLATE
        template = self._jinja.get_template(template_name)
        funnel_max = 0.0
        if alert.funnel_breakdown:
            funnel_max = max(alert.funnel_breakdown.values(), default=0.0)
        html = template.render(
            alert=alert,
            dashboard_url=self._dashboard_url,
            app_version=self._settings.app_version,
            funnel_max=funnel_max,
        )

        message = EmailMessage()
        message["From"] = self._settings.email_user
        message["To"] = self._settings.email_to
        message["Subject"] = SUBJECT_FMT.format(
            severity=alert.severity,
            service=alert.service,
            when=alert.timestamp.strftime("%b %d %I:%M%p"),
        )
        message.set_content("Your email client does not support HTML.")
        message.add_alternative(html, subtype="html")
        return message

    # ── SMTP ─────────────────────────────────────────────────────────────

    async def _send_smtp(self, message: EmailMessage) -> None:
        await aiosmtplib.send(
            message,
            hostname=self._settings.email_host,
            port=self._settings.email_port,
            username=self._settings.email_user,
            password=self._settings.email_password.get_secret_value(),
            start_tls=self._settings.email_use_tls,
            timeout=SMTP_TIMEOUT_SEC,
        )


__all__ = ["EmailAlerter", "EmailResult"]
