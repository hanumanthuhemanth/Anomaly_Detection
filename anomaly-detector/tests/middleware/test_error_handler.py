"""Tests for the centralized FastAPI exception handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel
from redis.exceptions import RedisError

from app.middleware.error_handler import register_exception_handlers
from app.middleware.request_id import HEADER_NAME, RequestIdMiddleware

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class _Body(BaseModel):
    name: str


@pytest.fixture
def app_() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)
    register_exception_handlers(app)

    @app.get("/raise/boom")
    async def _boom() -> dict[str, str]:
        msg = "synthetic boom"
        raise RuntimeError(msg)

    @app.get("/raise/redis")
    async def _redis() -> dict[str, str]:
        msg = "synthetic redis"
        raise RedisError(msg)

    @app.get("/raise/http")
    async def _http() -> dict[str, str]:
        raise HTTPException(status_code=404, detail="nope")

    @app.post("/echo")
    async def _echo(body: _Body) -> dict[str, str]:
        return {"name": body.name}

    return app


@pytest.fixture
async def client(app_: FastAPI) -> AsyncIterator[AsyncClient]:
    # raise_app_exceptions=False because Starlette's ServerErrorMiddleware
    # sends the handler's response AND then re-raises the original exception
    # so the wrapping server can log + continue; in tests we just want the
    # response and let the framework swallow the re-raise.
    transport = ASGITransport(app=app_, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_catch_all_returns_sanitized_500(client: AsyncClient) -> None:
    r = await client.get("/raise/boom")
    assert r.status_code == 500
    body = r.json()
    assert body["detail"] == "internal error"
    assert body["request_id"] is not None
    # Critically: no leaked internals.
    serialized = r.text.lower()
    assert "runtimeerror" not in serialized
    assert "synthetic" not in serialized


async def test_redis_error_returns_503(client: AsyncClient) -> None:
    r = await client.get("/raise/redis")
    assert r.status_code == 503
    body = r.json()
    assert body["detail"] == "redis unavailable"
    assert body["request_id"] is not None
    assert "synthetic" not in r.text


async def test_http_exception_passthrough(client: AsyncClient) -> None:
    r = await client.get("/raise/http")
    assert r.status_code == 404
    body = r.json()
    assert body["detail"] == "nope"
    assert body["request_id"] is not None


async def test_validation_error_shape(client: AsyncClient) -> None:
    r = await client.post("/echo", json={"wrong": "field"})
    assert r.status_code == 422
    body = r.json()
    assert isinstance(body["detail"], list)
    assert body["request_id"] is not None


async def test_request_id_header_echoed_on_error(client: AsyncClient) -> None:
    r = await client.get("/raise/boom", headers={HEADER_NAME: "my-trace-id"})
    assert r.status_code == 500
    assert r.headers[HEADER_NAME] == "my-trace-id"
    assert r.json()["request_id"] == "my-trace-id"


async def test_request_id_set_when_no_inbound_header(client: AsyncClient) -> None:
    r = await client.get("/raise/boom")
    rid = r.json()["request_id"]
    assert isinstance(rid, str)
    assert len(rid) == 32


async def test_500_does_not_disclose_exception_type(client: AsyncClient) -> None:
    """Defense in depth: the response body must not mention RuntimeError, etc."""
    r = await client.get("/raise/boom")
    body_text = r.text.lower()
    for forbidden in ("runtimeerror", "traceback", "synthetic", "valueerror"):
        assert forbidden not in body_text
