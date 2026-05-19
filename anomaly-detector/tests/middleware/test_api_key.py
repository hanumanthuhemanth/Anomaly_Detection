"""Tests for ApiKeyMiddleware."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.middleware.api_key import ApiKeyMiddleware

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _build_app(api_key: str = "secret-key", exempt: tuple[str, ...] = ("/health",)) -> FastAPI:
    app = FastAPI()
    app.add_middleware(ApiKeyMiddleware, api_key=api_key, exempt_paths=exempt)

    @app.get("/health")
    async def _h() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/protected")
    async def _p() -> dict[str, str]:
        return {"hello": "world"}

    @app.get("/static/style.css")
    async def _s() -> dict[str, str]:
        return {"css": ""}

    return app


@pytest.fixture
async def client_factory() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=_build_app()), base_url="http://test") as c:
        yield c


# ─── 401 paths ───────────────────────────────────────────────────────────────


async def test_missing_header_returns_401(client_factory: AsyncClient) -> None:
    r = await client_factory.get("/protected")
    assert r.status_code == 401
    assert r.json() == {"detail": "Invalid or missing API key"}


async def test_wrong_token_returns_401(client_factory: AsyncClient) -> None:
    r = await client_factory.get("/protected", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401


async def test_missing_bearer_prefix_returns_401(client_factory: AsyncClient) -> None:
    r = await client_factory.get("/protected", headers={"Authorization": "secret-key"})
    assert r.status_code == 401


async def test_lowercase_bearer_returns_401(client_factory: AsyncClient) -> None:
    """Bearer scheme is case-sensitive per our policy."""
    r = await client_factory.get("/protected", headers={"Authorization": "bearer secret-key"})
    assert r.status_code == 401


async def test_whitespace_only_token_returns_401(client_factory: AsyncClient) -> None:
    r = await client_factory.get("/protected", headers={"Authorization": "Bearer    "})
    assert r.status_code == 401


# ─── 200 path ────────────────────────────────────────────────────────────────


async def test_correct_token_passes(client_factory: AsyncClient) -> None:
    r = await client_factory.get("/protected", headers={"Authorization": "Bearer secret-key"})
    assert r.status_code == 200
    assert r.json() == {"hello": "world"}


# ─── Exempt paths ────────────────────────────────────────────────────────────


async def test_exempt_exact_bypasses_check(client_factory: AsyncClient) -> None:
    r = await client_factory.get("/health")
    assert r.status_code == 200


async def test_exempt_prefix_bypasses_check() -> None:
    app = _build_app(exempt=("/static/",))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get("/static/style.css")
    assert r.status_code == 200


# ─── Construction ────────────────────────────────────────────────────────────


def test_empty_api_key_raises_at_construction() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ApiKeyMiddleware(object(), api_key="")
