"""Tests for the typed Settings class."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _reset_settings_singleton() -> None:
    """Ensure each test starts with a fresh Settings singleton."""
    import app.config

    app.config._settings = None


def _base_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Apply the minimum env required for Settings() to load."""
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "alerts@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "test")
    monkeypatch.setenv("EMAIL_TO", "oncall@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")


# ─── Happy path ──────────────────────────────────────────────────────────────


def test_loads_with_minimum_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    s = Settings()  # type: ignore[call-arg]
    assert s.env == "dev"
    assert s.api_key.get_secret_value() == "test-api-key"
    assert s.allowed_ips == []
    assert s.funnel_events  # has defaults


def test_singleton_returns_same_instance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    assert get_settings() is get_settings()


# ─── Missing required vars ───────────────────────────────────────────────────


def test_missing_api_key_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_missing_admin_password_hash_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.delenv("ADMIN_PASSWORD_HASH", raising=False)
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


# ─── Comma-separated parsing ─────────────────────────────────────────────────


def test_allowed_ips_csv_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ALLOWED_IPS", "10.0.0.1, 192.168.1.0/24 ,2001:db8::/32")
    s = Settings()  # type: ignore[call-arg]
    assert s.allowed_ips == ["10.0.0.1", "192.168.1.0/24", "2001:db8::/32"]


def test_allowed_ips_empty_string_to_empty_list(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ALLOWED_IPS", "")
    s = Settings()  # type: ignore[call-arg]
    assert s.allowed_ips == []


def test_allowed_ips_invalid_entry_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ALLOWED_IPS", "not-an-ip")
    with pytest.raises(ValidationError, match="not a valid IP"):
        Settings()  # type: ignore[call-arg]


def test_allowed_ips_invalid_cidr_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ALLOWED_IPS", "10.0.0.0/99")
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_funnel_events_csv_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("FUNNEL_EVENTS", "page_view,signup,purchase")
    s = Settings()  # type: ignore[call-arg]
    assert s.funnel_events == ["page_view", "signup", "purchase"]


def test_funnel_events_invalid_name_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("FUNNEL_EVENTS", "page view")  # space
    with pytest.raises(ValidationError, match="disallowed characters"):
        Settings()  # type: ignore[call-arg]


# ─── Cron validation ─────────────────────────────────────────────────────────


def test_retrain_schedule_must_be_five_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("RETRAIN_SCHEDULE", "0 2 * *")  # only 4 fields
    with pytest.raises(ValidationError, match="5-field cron"):
        Settings()  # type: ignore[call-arg]


# ─── Numeric bounds ──────────────────────────────────────────────────────────


def test_anomaly_threshold_out_of_range_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ANOMALY_THRESHOLD", "1.5")
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_email_port_invalid_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("EMAIL_PORT", "0")
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


# ─── Directory creation ──────────────────────────────────────────────────────


def test_model_dirs_created_on_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    s = Settings()  # type: ignore[call-arg]
    assert s.model_dir.exists()
    assert s.model_dir.is_dir()
    assert s.log_buffer_dir.exists()
    assert s.history_dir.exists()
    assert s.alert_db_path.parent.exists()


# ─── SecretStr non-leakage ───────────────────────────────────────────────────


def test_secret_str_not_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("API_KEY", "super-secret-value-do-not-leak")
    s = Settings()  # type: ignore[call-arg]
    assert "super-secret-value-do-not-leak" not in repr(s)
    assert "super-secret-value-do-not-leak" not in str(s)
    # The value must still be retrievable explicitly.
    assert s.api_key.get_secret_value() == "super-secret-value-do-not-leak"


# ─── Log level normalization ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("info", "INFO"), ("Info", "INFO"), ("DEBUG", "DEBUG"), ("warn", "WARN")],
)
def test_log_level_uppercased(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw: str,
    expected: str,
) -> None:
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("LOG_LEVEL", raw)
    s = Settings()  # type: ignore[call-arg]
    assert s.log_level == expected
