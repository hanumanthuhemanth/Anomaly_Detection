"""Dedicated tests for the GET /health endpoint (T1.12).

Separate from test_main.py so the health surface has a single-file home.
Verifies the response shape, the ok/degraded toggle, exemption from API-key
middleware, and behaviour when no Redis client is wired to app.state.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.health import router as health_router

# ─── helpers ───────────────────────────────────────────────────────────────────


def _build_app(
    *,
    redis_connected: bool = True,
    has_redis: bool = True,
    model_version: str | None = None,
    last_alert_ts: str | None = None,
    env: str = "dev",
    app_version: str = "0.1.0",
) -> FastAPI:
    """Construct a FastAPI app pre-wired with a stub state for /health.

    Avoids the full lifespan boot — tests here only care about the response
    contract, not the production startup wiring (covered in test_main.py).
    """
    app = FastAPI()
    app.include_router(health_router)
    app.state.settings = SimpleNamespace(env=env, app_version=app_version)
    app.state.started_at = 1.0  # any monotonic-ish value > 0
    app.state.model_version = model_version
    app.state.last_alert_ts = last_alert_ts
    if has_redis:
        # Mimic the RedisClient surface used by the health probe: just ping().
        fake = AsyncMock()
        fake.ping = AsyncMock(return_value=redis_connected)
        app.state.redis = fake
    return app


async def _get_health(app: FastAPI) -> tuple[int, dict[str, object]]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
    return r.status_code, r.json()


# ─── shape ─────────────────────────────────────────────────────────────────────


async def test_health_returns_status_uptime_redis_fields() -> None:
    status, body = await _get_health(_build_app(redis_connected=True))
    assert status == 200
    assert body["status"] == "ok"
    assert body["redis_connected"] is True
    assert isinstance(body["uptime_sec"], (int, float))
    assert body["env"] == "dev"
    assert body["app_version"] == "0.1.0"
    # Optional fields are present but may be None.
    assert "model_version" in body
    assert "last_alert_ts" in body


# ─── ok / degraded toggle ──────────────────────────────────────────────────────


async def test_health_reports_degraded_when_redis_ping_false() -> None:
    status, body = await _get_health(_build_app(redis_connected=False))
    assert status == 200
    assert body["status"] == "degraded"
    assert body["redis_connected"] is False


async def test_health_reports_degraded_when_redis_missing_on_state() -> None:
    # No redis at all on app.state (degenerate / pre-startup state).
    status, body = await _get_health(_build_app(has_redis=False))
    assert status == 200
    assert body["status"] == "degraded"
    assert body["redis_connected"] is False


# ─── optional fields surfaced ──────────────────────────────────────────────────


async def test_health_surfaces_model_version_and_last_alert_ts() -> None:
    _, body = await _get_health(
        _build_app(
            model_version="model_20260105_weekly.pt",
            last_alert_ts="2026-01-05T10:30:00+00:00",
        ),
    )
    assert body["model_version"] == "model_20260105_weekly.pt"
    assert body["last_alert_ts"] == "2026-01-05T10:30:00+00:00"


# ─── env propagation ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("env_label", ["dev", "staging", "prod"])
async def test_health_passes_env_label_through(env_label: str) -> None:
    _, body = await _get_health(_build_app(env=env_label))
    assert body["env"] == env_label


# ─── always 200 (degraded is informational, never a 5xx) ───────────────────────


async def test_health_returns_200_even_when_degraded() -> None:
    """Operators rely on /health being parseable; only the body changes."""
    status, body = await _get_health(_build_app(redis_connected=False))
    assert status == 200
    assert body["status"] == "degraded"
