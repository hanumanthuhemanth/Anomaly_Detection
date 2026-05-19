"""T6.8 — verify dashboard API routers + SPA static mount are wired into main."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from httpx import ASGITransport, AsyncClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fastapi import FastAPI


@pytest.fixture
def frontend_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "frontend-dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        "<!doctype html><title>spa</title><body>spa</body>",
        encoding="utf-8",
    )
    (dist / "asset.js").write_text("console.log('hi');", encoding="utf-8")
    return dist


@pytest.fixture(autouse=True)
def _env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frontend_dist: Path,
) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "phase6-key")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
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
    monkeypatch.setenv("FRONTEND_DIST_DIR", str(frontend_dist))
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")


@pytest.fixture
def app_() -> FastAPI:
    from app.dashboard.auth_router import reset_rate_limiter
    from app.main import create_app

    reset_rate_limiter()
    return create_app()


@pytest.fixture
async def client(app_: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app_)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ── Routes that should exist and respond 401 without a JWT ──────────────


async def test_auth_login_route_mounted(client: AsyncClient) -> None:
    r = await client.post("/auth/login", json={})
    assert r.status_code == 422  # missing username/password


async def test_alerts_list_route_mounted(client: AsyncClient) -> None:
    r = await client.get("/dashboard/alerts")
    assert r.status_code == 401  # JWT required


async def test_alerts_detail_route_mounted(client: AsyncClient) -> None:
    r = await client.get(
        "/dashboard/alerts/00000000-0000-0000-0000-000000000000",
    )
    assert r.status_code == 401


async def test_feedback_route_mounted(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/alerts/00000000-0000-0000-0000-000000000000/feedback",
        json={"label": "real"},
    )
    assert r.status_code == 401


async def test_stats_route_mounted(client: AsyncClient) -> None:
    r = await client.get("/dashboard/stats")
    assert r.status_code == 401


async def test_sse_route_mounted(client: AsyncClient) -> None:
    r = await client.get("/dashboard/scores/live")
    assert r.status_code == 401


async def test_model_versions_route_mounted(client: AsyncClient) -> None:
    r = await client.get("/dashboard/model/versions")
    assert r.status_code == 401


async def test_model_rollback_route_mounted(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        json={"version": "x.pt", "confirm": True},
    )
    assert r.status_code == 401


# ── Static SPA mount ────────────────────────────────────────────────────


async def test_spa_index_served_at_dashboard_root(client: AsyncClient) -> None:
    r = await client.get("/dashboard/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "spa" in r.text


async def test_spa_assets_served(client: AsyncClient) -> None:
    r = await client.get("/dashboard/asset.js")
    assert r.status_code == 200
    assert "console.log" in r.text


async def test_spa_unknown_route_falls_back_to_index(client: AsyncClient) -> None:
    """html=True: any path that isn't a real file falls back to index.html."""
    r = await client.get("/dashboard/some-spa-route")
    assert r.status_code == 200
    assert "spa" in r.text


async def test_spa_does_not_shadow_api(client: AsyncClient) -> None:
    """Routes registered before the mount take precedence — /dashboard/alerts
    is the API list (401), not the static SPA (200)."""
    r = await client.get("/dashboard/alerts")
    assert r.status_code == 401
