"""Tests for JWT helpers."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt as jose_jwt

from app.security.jwt import (
    JwtExpired,
    JwtInvalid,
    create_access_token,
    decode_access_token,
    get_current_user,
)


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Provide a deterministic settings instance for each test."""
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-for-unit-tests")
    monkeypatch.setenv("JWT_EXPIRY_HOURS", "1")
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


# ─── Encode/decode roundtrip ─────────────────────────────────────────────────


def test_create_and_decode_roundtrip() -> None:
    token = create_access_token("alice")
    payload = decode_access_token(token)
    assert payload["sub"] == "alice"
    assert payload["iss"] == "anomaly-detector"
    assert "jti" in payload
    assert "iat" in payload
    assert "exp" in payload


def test_two_tokens_have_different_jti() -> None:
    a = create_access_token("alice")
    b = create_access_token("alice")
    assert decode_access_token(a)["jti"] != decode_access_token(b)["jti"]


# ─── Failure paths ───────────────────────────────────────────────────────────


def test_expired_token_raises_jwt_expired() -> None:
    # Build a token with exp in the past.
    from app.config import get_settings

    secret = get_settings().jwt_secret.get_secret_value()
    payload = {
        "sub": "alice",
        "iat": int(time.time()) - 7200,
        "exp": int(time.time()) - 60,
        "jti": "xyz",
        "iss": "anomaly-detector",
    }
    token = jose_jwt.encode(payload, secret, algorithm="HS256")
    with pytest.raises(JwtExpired):
        decode_access_token(token)


def test_tampered_signature_raises_jwt_invalid() -> None:
    token = create_access_token("alice")
    tampered = token[:-2] + ("AA" if token[-2:] != "AA" else "BB")
    with pytest.raises(JwtInvalid):
        decode_access_token(tampered)


def test_wrong_issuer_raises_jwt_invalid() -> None:
    from app.config import get_settings

    secret = get_settings().jwt_secret.get_secret_value()
    payload = {
        "sub": "alice",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
        "jti": "xyz",
        "iss": "other-app",
    }
    token = jose_jwt.encode(payload, secret, algorithm="HS256")
    with pytest.raises(JwtInvalid):
        decode_access_token(token)


def test_missing_required_claim_raises_jwt_invalid() -> None:
    from app.config import get_settings

    secret = get_settings().jwt_secret.get_secret_value()
    # No 'sub' claim.
    payload = {
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
        "iss": "anomaly-detector",
    }
    token = jose_jwt.encode(payload, secret, algorithm="HS256")
    with pytest.raises(JwtInvalid):
        decode_access_token(token)


# ─── FastAPI dependency ──────────────────────────────────────────────────────


def test_get_current_user_returns_subject() -> None:
    app = FastAPI()

    @app.get("/me")
    def me(user: str = pytest.importorskip("fastapi").Depends(get_current_user)) -> dict[str, str]:
        return {"user": user}

    token = create_access_token("alice")
    with TestClient(app) as client:
        r = client.get("/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json() == {"user": "alice"}


def test_get_current_user_missing_token_returns_401() -> None:
    app = FastAPI()

    @app.get("/me")
    def me(user: str = pytest.importorskip("fastapi").Depends(get_current_user)) -> dict[str, str]:
        return {"user": user}

    with TestClient(app) as client:
        r = client.get("/me")
    assert r.status_code == 401


def test_get_current_user_expired_returns_401() -> None:
    from app.config import get_settings

    secret = get_settings().jwt_secret.get_secret_value()
    payload = {
        "sub": "alice",
        "iat": int(time.time()) - 7200,
        "exp": int(time.time()) - 60,
        "jti": "xyz",
        "iss": "anomaly-detector",
    }
    expired = jose_jwt.encode(payload, secret, algorithm="HS256")

    app = FastAPI()

    @app.get("/me")
    def me(user: str = pytest.importorskip("fastapi").Depends(get_current_user)) -> dict[str, str]:
        return {"user": user}

    with TestClient(app) as client:
        r = client.get("/me", headers={"Authorization": f"Bearer {expired}"})
    assert r.status_code == 401
    assert "expired" in r.json()["detail"].lower()
