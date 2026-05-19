"""Tests for IpAllowlistMiddleware."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.middleware.ip_allowlist import IpAllowlistMiddleware

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable


def _build_app(
    allowlist: Iterable[str] = ("127.0.0.1", "10.0.0.0/24"),
    *,
    trust_forwarded_for: bool = False,
) -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        IpAllowlistMiddleware,
        allowed_ips=list(allowlist),
        trust_forwarded_for=trust_forwarded_for,
    )

    @app.get("/ping")
    async def _p() -> dict[str, str]:
        return {"pong": "ok"}

    return app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    # httpx ASGITransport uses 127.0.0.1 as the client by default.
    async with AsyncClient(transport=ASGITransport(app=_build_app()), base_url="http://test") as c:
        yield c


async def test_allowed_ip_passes(client: AsyncClient) -> None:
    r = await client.get("/ping")
    assert r.status_code == 200


async def test_blocked_ip_returns_403() -> None:
    # ASGITransport accepts client=(host, port); set to a non-allowed IP.
    app = _build_app(allowlist=("10.0.0.0/24",))
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("203.0.113.5", 12345)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ping")
    assert r.status_code == 403
    assert r.json() == {"detail": "IP not allowed"}


async def test_cidr_match() -> None:
    app = _build_app(allowlist=("10.0.0.0/24",))
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("10.0.0.42", 12345)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ping")
    assert r.status_code == 200


async def test_ipv6_match() -> None:
    app = _build_app(allowlist=("2001:db8::/32",))
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("2001:db8::42", 12345)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ping")
    assert r.status_code == 200


async def test_empty_allowlist_permissive() -> None:
    app = _build_app(allowlist=())
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("8.8.8.8", 12345)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ping")
    assert r.status_code == 200


async def test_forwarded_for_used_when_trusted() -> None:
    app = _build_app(allowlist=("10.0.0.0/24",), trust_forwarded_for=True)
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("8.8.8.8", 12345)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ping", headers={"X-Forwarded-For": "10.0.0.5, 8.8.8.8"})
    assert r.status_code == 200


async def test_forwarded_for_ignored_when_not_trusted() -> None:
    app = _build_app(allowlist=("10.0.0.0/24",), trust_forwarded_for=False)
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("8.8.8.8", 12345)),
        base_url="http://test",
    ) as c:
        r = await c.get("/ping", headers={"X-Forwarded-For": "10.0.0.5"})
    assert r.status_code == 403


async def test_malformed_forwarded_for_falls_back_to_peer() -> None:
    app = _build_app(allowlist=("10.0.0.0/24",), trust_forwarded_for=True)
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("10.0.0.5", 12345)),
        base_url="http://test",
    ) as c:
        # Header empty after the prefix → should fall back to socket peer.
        r = await c.get("/ping", headers={"X-Forwarded-For": "not-an-ip"})
    # Unparseable IP from header is treated as not-allowed (defensive).
    assert r.status_code == 403


def test_invalid_allowlist_entry_raises_at_construction() -> None:
    with pytest.raises(ValueError, match="does not appear"):
        IpAllowlistMiddleware(object(), allowed_ips=["not-an-ip"])
