"""ASGI middleware that binds a request id ContextVar for every HTTP call.

The id comes from the incoming ``X-Request-Id`` header when present
(useful for tracing across an upstream load balancer); otherwise a fresh
hex uuid4 is generated. The same value is echoed back as the
``X-Request-Id`` response header so callers can correlate.

This is a *pure ASGI* middleware (not ``BaseHTTPMiddleware``) so that:
1. The ContextVar binding stays in effect while Starlette's
   ``ServerErrorMiddleware`` catches an unhandled exception and dispatches
   to the global error handler — BaseHTTPMiddleware unwinds before
   ServerErrorMiddleware sees the exception, leaving the ContextVar reset.
2. The request id is also stored on ``scope['state']`` so the exception
   handler can read it via ``request.state.request_id`` even when the
   ContextVar was reset by a parent middleware.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.logging_config import new_request_id, request_id_var

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

HEADER_NAME: str = "X-Request-Id"
_HEADER_NAME_BYTES: bytes = HEADER_NAME.lower().encode("latin-1")


def _extract_header(scope: Scope) -> str | None:
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    for name, value in headers:
        if name == _HEADER_NAME_BYTES:
            try:
                return value.decode("latin-1")
            except UnicodeDecodeError:
                return None
    return None


class RequestIdMiddleware:
    """Pure-ASGI middleware that sets the request id ContextVar + response header."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the downstream ASGI app."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Inject the request id into ContextVar + scope.state + response header."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rid = _extract_header(scope) or new_request_id()
        rid_bytes = rid.encode("latin-1")
        # Make the id visible to exception handlers via request.state.request_id.
        state = scope.setdefault("state", {})
        state["request_id"] = rid
        token = request_id_var.set(rid)

        async def _send_with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                if not any(name == _HEADER_NAME_BYTES for name, _ in headers):
                    headers.append((_HEADER_NAME_BYTES, rid_bytes))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, _send_with_header)
        finally:
            request_id_var.reset(token)


__all__ = ["HEADER_NAME", "RequestIdMiddleware"]
