"""Typed application settings loaded from environment variables.

All numeric thresholds, timeouts, intervals, and paths live here. No magic
numbers in business logic; no scattered `os.getenv` calls.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self

from anomaly_shared.schemas.log_event import SERVICE_REGEX
from pydantic import (
    BeforeValidator,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_logger = logging.getLogger(__name__)


def _split_csv(value: object) -> list[str]:
    """Split a comma-separated env string into a stripped list; pass lists through.

    Empty string → empty list. Whitespace-only entries are dropped.
    """
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    msg = f"expected str or list, got {type(value).__name__}"
    raise ValueError(msg)


CommaList = Annotated[list[str], NoDecode, BeforeValidator(_split_csv)]
Env = Literal["dev", "staging", "prod"]
Device = Literal["cpu", "cuda"]
LogLevelName = Literal["DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """All runtime configuration, sourced from environment variables + .env file."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
        secrets_dir=None,
    )

    # ── Application ──────────────────────────────────────────────────────────
    env: Env = "dev"
    app_version: str = "0.1.0"
    log_level: LogLevelName = "INFO"
    device: Device = "cpu"

    # ── Security ─────────────────────────────────────────────────────────────
    api_key: SecretStr
    allowed_ips: CommaList = Field(default_factory=list)
    trust_forwarded_for: bool = False
    jwt_secret: SecretStr
    jwt_expiry_hours: int = Field(default=24, ge=1, le=24 * 14)
    admin_user: str = Field(min_length=1, max_length=64)
    admin_password_hash: SecretStr

    # ── Email ────────────────────────────────────────────────────────────────
    email_host: str = Field(min_length=1)
    email_port: int = Field(default=587, ge=1, le=65535)
    email_user: str = Field(min_length=1)
    email_password: SecretStr
    email_to: str = Field(min_length=1)
    email_use_tls: bool = True

    # ── Redis ────────────────────────────────────────────────────────────────
    redis_url: str = "redis://redis:6379"
    redis_max_connections: int = Field(default=50, ge=1, le=10_000)
    redis_timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)

    # ── Retry backoff (used by app/utils/retry.py) ───────────────────────────
    retry_max_attempts: int = Field(default=3, ge=1, le=10)
    retry_initial_wait_sec: float = Field(default=1.0, gt=0.0, le=60.0)
    retry_max_wait_sec: float = Field(default=10.0, gt=0.0, le=300.0)

    # ── Paths (inside container; bind-mounted from host) ─────────────────────
    model_dir: Path = Path("/app/data/models")
    log_buffer_dir: Path = Path("/app/data/logs")
    alert_db_path: Path = Path("/app/data/alerts.db")
    history_dir: Path = Path("/app/data/history")
    frontend_dist_dir: Path = Path("/app/frontend/dist")

    # ── Detection thresholds & windowing ─────────────────────────────────────
    anomaly_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    alert_cooldown_sec: int = Field(default=600, ge=0)
    log_window_size: int = Field(default=20, ge=2, le=1024)
    funnel_bucket_sec: int = Field(default=60, ge=1)
    dynamic_threshold_window_days: int = Field(default=7, ge=1, le=90)

    # ── Retrain (weekly fine-tune) ───────────────────────────────────────────
    retrain_schedule: str = "0 2 * * 0"
    retrain_epochs: int = Field(default=10, ge=1, le=1000)
    retrain_lr: float = Field(default=1e-4, gt=0.0, le=1.0)
    threshold_tuner_lookback_days: int = Field(default=30, ge=1, le=365)
    threshold_tuner_min_per_label: int = Field(default=10, ge=1, le=100_000)
    threshold_tuner_min: float = Field(default=0.5, ge=0.0, le=1.0)
    threshold_tuner_max: float = Field(default=0.95, ge=0.0, le=1.0)
    auto_label_error_threshold: int = Field(default=20, ge=1, le=10_000)
    auto_label_window_sec: int = Field(default=30 * 60, ge=1, le=24 * 3600)
    fine_tuner_min_samples: int = Field(default=100, ge=1, le=1_000_000)
    fine_tuner_grad_clip: float = Field(default=5.0, gt=0.0, le=1_000.0)

    # ── Retention (T8.5) ─────────────────────────────────────────────────────
    retention_schedule: str = "0 3 * * *"
    retention_redis_hot_days: int = Field(default=7, ge=1, le=365)
    retention_sqlite_keep_days: int = Field(default=90, ge=1, le=3650)
    retention_stream_keep_days: int = Field(default=7, ge=1, le=365)
    retention_feedback_keep_days: int = Field(default=30, ge=1, le=365)

    # ── Dashboard auth rate limiting ─────────────────────────────────────────
    login_rate_limit_max_attempts: int = Field(default=5, ge=1, le=1000)
    login_rate_limit_window_sec: int = Field(default=300, ge=1, le=86_400)

    # ── Dashboard listing caps ───────────────────────────────────────────────
    dashboard_list_hot_max: int = Field(default=1_000, ge=1, le=100_000)
    dashboard_list_cold_max: int = Field(default=10_000, ge=1, le=1_000_000)

    # ── Dashboard SSE intervals (seconds) ────────────────────────────────────
    dashboard_sse_heartbeat_sec: float = Field(default=30.0, gt=0.0, le=3600.0)
    dashboard_sse_data_sec: float = Field(default=60.0, gt=0.0, le=3600.0)

    # ── Funnel events ────────────────────────────────────────────────────────
    funnel_events: CommaList = Field(
        default_factory=lambda: [
            "page_view",
            "add_to_cart",
            "checkout_started",
            "checkout_completed",
            "purchase",
            "signup",
            "login",
            "feature_used",
        ],
    )

    # ── Validators ───────────────────────────────────────────────────────────

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_level(cls, value: object) -> object:
        """Normalize log level to upper case (e.g. 'info' → 'INFO')."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("allowed_ips")
    @classmethod
    def _validate_allowed_ips(cls, value: list[str]) -> list[str]:
        """Validate every entry is a valid IPv4/IPv6 address or CIDR network.

        Bare IPs are kept as-is; CIDR is preserved verbatim. Invalid entries fail
        startup (loudly) rather than per-request.
        """
        for entry in value:
            try:
                ipaddress.ip_network(entry, strict=False)
            except ValueError as exc:
                msg = f"allowed_ips entry {entry!r} is not a valid IP or CIDR"
                raise ValueError(msg) from exc
        return value

    @field_validator("retrain_schedule", "retention_schedule")
    @classmethod
    def _validate_cron(cls, value: str) -> str:
        """Sanity-check the cron expression has 5 whitespace-separated parts."""
        parts = value.split()
        if len(parts) != 5:  # noqa: PLR2004  (cron spec has exactly 5 fields)
            msg = f"schedule must be a 5-field cron expression, got {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("funnel_events")
    @classmethod
    def _validate_funnel_event_names(cls, value: list[str]) -> list[str]:
        """Funnel event names must match the same regex as service names."""
        pattern = re.compile(SERVICE_REGEX)
        for event in value:
            if not pattern.match(event):
                msg = f"funnel_events entry {event!r} contains disallowed characters"
                raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _ensure_dirs(self) -> Self:
        """Create all required directories on settings load."""
        for path in (self.model_dir, self.log_buffer_dir, self.history_dir):
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                # Permission denied or read-only fs — fail loudly at startup.
                msg = f"could not create directory {path}: {exc}"
                raise ValueError(msg) from exc
        # alert_db_path's parent must exist for SQLite to open it.
        try:
            self.alert_db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            msg = f"could not create alert_db parent dir {self.alert_db_path.parent}: {exc}"
            raise ValueError(msg) from exc
        return self

    @model_validator(mode="after")
    def _warn_on_empty_allowlist_in_prod(self) -> Self:
        """In prod, an empty IP allowlist is a misconfiguration — warn loudly."""
        if self.env == "prod" and not self.allowed_ips:
            _logger.warning(
                "settings_empty_allowlist_in_prod",
                extra={"env": self.env},
            )
        return self


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide Settings singleton (instantiated lazily)."""
    global _settings  # noqa: PLW0603  (intentional process-wide singleton)
    if _settings is None:
        _settings = Settings()  # type: ignore[call-arg]
    return _settings


__all__ = ["Device", "Env", "LogLevelName", "Settings", "get_settings"]
