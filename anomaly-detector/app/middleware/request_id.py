"""ASGI middleware that binds a request id ContextVar for every HTTP call.

The id comes from the incoming ``X-Request-Id`` header when present
(useful for tracing across an upstream load balancer); otherwise a fresh
hex uuid4 is generated. The same value is echoed back as the
``X-Request-Id`` response header so callers can correlate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from starlette.middleware.base import BaseHTTPMiddleware

from app.logging_config import new_request_id, request_id_var

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from starlette.requests import Request
    from starlette.responses import Response

HEADER_NAME: str = "X-Request-Id"


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Set request_id ContextVar from header or fresh uuid; echo on response."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Bind the id, dispatch, echo the header, restore prior value."""
        rid = request.headers.get(HEADER_NAME) or new_request_id()
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers.setdefault(HEADER_NAME, rid)
        return response


__all__ = ["HEADER_NAME", "RequestIdMiddleware"]
