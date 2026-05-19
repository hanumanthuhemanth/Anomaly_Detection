"""Tests for the dashboard auth router (POST /auth/login)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.dashboard.auth_router import (
    LoginRateLimiter,
    reset_rate_limiter,
    router,
)
from app.security.jwt import decode_access_token
from app.security.passwords import hash_password

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


_TEST_USERNAME = "admin"
_TEST_PASSWORD = "s3cret-pw"
_TEST_PASSWORD_HASH = hash_password(_TEST_PASSWORD)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.config

    app.config._settings = None
    reset_rate_limiter()
    monkeypatch.setenv("API_KEY", "test-api-key-32-hex-chars-AAAAAAAAAAAAAAAAA")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
    monkeypatch.setenv("ADMIN_USER", _TEST_USERNAME)
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", _TEST_PASSWORD_HASH)
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "u")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")
    monkeypatch.setenv("EMAIL_TO", "to@example.test")
    monkeypatch.setenv("MODEL_DIR", "/tmp/anomaly-test-auth/models")
    monkeypatch.setenv("LOG_BUFFER_DIR", "/tmp/anomaly-test-auth/logs")
    monkeypatch.setenv("ALERT_DB_PATH", "/tmp/anomaly-test-auth/alerts.db")
    monkeypatch.setenv("HISTORY_DIR", "/tmp/anomaly-test-auth/history")
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=_app())
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_login_success(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={"username": _TEST_USERNAME, "password": _TEST_PASSWORD},
    )
    assert r.status_code == 200
    body = r.json()
    assert "token" in body
    assert body["expires_in"] == 24 * 3600
    decoded = decode_access_token(body["token"])
    assert decoded["sub"] == _TEST_USERNAME


async def test_login_wrong_password(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={"username": _TEST_USERNAME, "password": "wrong"},
    )
    assert r.status_code == 401
    assert r.json()["detail"] == "invalid credentials"


async def test_login_wrong_user(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={"username": "intruder", "password": _TEST_PASSWORD},
    )
    assert r.status_code == 401


async def test_login_missing_body(client: AsyncClient) -> None:
    r = await client.post("/auth/login", json={})
    assert r.status_code == 422


async def test_login_empty_username(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={"username": "", "password": _TEST_PASSWORD},
    )
    assert r.status_code == 422


async def test_login_empty_password(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={"username": _TEST_USERNAME, "password": ""},
    )
    assert r.status_code == 422


async def test_login_rejects_extra_fields(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={
            "username": _TEST_USERNAME,
            "password": _TEST_PASSWORD,
            "ignored_extra": "x",
        },
    )
    assert r.status_code == 422


async def test_login_oversize_password(client: AsyncClient) -> None:
    r = await client.post(
        "/auth/login",
        json={"username": _TEST_USERNAME, "password": "x" * 200},
    )
    assert r.status_code == 422


async def test_rate_limit_triggers_after_max_attempts(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", "3")
    import app.config

    app.config._settings = None
    reset_rate_limiter()

    # 3 successful-or-failed attempts allowed.
    for _ in range(3):
        r = await client.post(
            "/auth/login",
            json={"username": _TEST_USERNAME, "password": "wrong"},
        )
        assert r.status_code == 401

    # 4th attempt is throttled.
    r = await client.post(
        "/auth/login",
        json={"username": _TEST_USERNAME, "password": _TEST_PASSWORD},
    )
    assert r.status_code == 429
    assert "too many" in r.json()["detail"].lower()


async def test_rate_limit_counts_successful_attempts(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", "2")
    import app.config

    app.config._settings = None
    reset_rate_limiter()

    for _ in range(2):
        r = await client.post(
            "/auth/login",
            json={"username": _TEST_USERNAME, "password": _TEST_PASSWORD},
        )
        assert r.status_code == 200

    r = await client.post(
        "/auth/login",
        json={"username": _TEST_USERNAME, "password": _TEST_PASSWORD},
    )
    assert r.status_code == 429


def test_rate_limiter_unit_basic() -> None:
    limiter = LoginRateLimiter(max_attempts=3, window_sec=60)
    for _ in range(3):
        assert limiter.try_acquire("1.2.3.4") is True
    assert limiter.try_acquire("1.2.3.4") is False


def test_rate_limiter_unit_per_ip_buckets() -> None:
    limiter = LoginRateLimiter(max_attempts=2, window_sec=60)
    assert limiter.try_acquire("a") is True
    assert limiter.try_acquire("a") is True
    assert limiter.try_acquire("a") is False
    # Different IP has its own bucket.
    assert limiter.try_acquire("b") is True


def test_rate_limiter_unit_window_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.dashboard.auth_router as ar

    fake_now = [1000.0]

    def _now() -> float:
        return fake_now[0]

    monkeypatch.setattr(ar.time, "monotonic", _now)
    limiter = LoginRateLimiter(max_attempts=2, window_sec=60)
    assert limiter.try_acquire("ip") is True
    assert limiter.try_acquire("ip") is True
    assert limiter.try_acquire("ip") is False
    # Move past the window.
    fake_now[0] += 61.0
    assert limiter.try_acquire("ip") is True


def test_rate_limiter_unknown_ip_falls_back_to_shared_bucket() -> None:
    limiter = LoginRateLimiter(max_attempts=2, window_sec=60)
    assert limiter.try_acquire(None) is True
    assert limiter.try_acquire(None) is True
    assert limiter.try_acquire(None) is False


def test_rate_limiter_construction_rejects_invalid_args() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        LoginRateLimiter(max_attempts=0, window_sec=60)
    with pytest.raises(ValueError, match="window_sec"):
        LoginRateLimiter(max_attempts=5, window_sec=0)
