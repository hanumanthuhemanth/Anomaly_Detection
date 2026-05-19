"""Tests for the X-Request-Id middleware."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.logging_config import request_id_var
from app.middleware.request_id import HEADER_NAME, RequestIdMiddleware

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@pytest.fixture
def app_() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)

    @app.get("/echo")
    async def echo() -> dict[str, str | None]:
        return {"rid": request_id_var.get()}

    @app.get("/boom")
    async def boom() -> dict[str, str]:
        msg = "synthetic"
        raise RuntimeError(msg)

    return app


@pytest.fixture
async def client(app_: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app_)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_id_generated_when_no_header(client: AsyncClient) -> None:
    r = await client.get("/echo")
    assert r.status_code == 200
    rid = r.headers.get(HEADER_NAME)
    assert rid is not None
    assert len(rid) == 32
    assert r.json()["rid"] == rid


async def test_existing_header_propagated(client: AsyncClient) -> None:
    r = await client.get("/echo", headers={HEADER_NAME: "supplied-id"})
    assert r.status_code == 200
    assert r.headers[HEADER_NAME] == "supplied-id"
    assert r.json()["rid"] == "supplied-id"


async def test_each_request_gets_fresh_id(client: AsyncClient) -> None:
    a = (await client.get("/echo")).headers[HEADER_NAME]
    b = (await client.get("/echo")).headers[HEADER_NAME]
    assert a != b


async def test_request_id_reset_after_response(client: AsyncClient) -> None:
    await client.get("/echo")
    assert request_id_var.get() is None
