"""Centralized FastAPI exception handlers.

Every response carries the request id from the ContextVar so an operator
can correlate a 5xx the client received with the structured log line the
server emitted.

The catch-all handler logs the full traceback at ERROR but never leaks
the exception type, message, or stack to the client — only a generic
``{"detail": "internal error", "request_id": "..."}`` envelope.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.logging_config import request_id_var
from app.middleware.request_id import HEADER_NAME

if TYPE_CHECKING:
    from fastapi import FastAPI, Request

_logger = logging.getLogger(__name__)


def _request_id_for(request: Request) -> str | None:
    """Pull the id from scope.state (set by RequestIdMiddleware) or ContextVar."""
    state = getattr(request, "state", None)
    if state is not None:
        rid = getattr(state, "request_id", None)
        if isinstance(rid, str) and rid:
            return rid
    return request_id_var.get()


def _envelope(request: Request, detail: object) -> dict[str, object]:
    return {"detail": detail, "request_id": _request_id_for(request)}


def _response(request: Request, status_code: int, detail: object) -> JSONResponse:
    response = JSONResponse(status_code=status_code, content=_envelope(request, detail))
    rid = _request_id_for(request)
    if rid is not None:
        response.headers.setdefault(HEADER_NAME, rid)
    return response


async def redis_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """503 + sanitized detail for any Redis client failure that escapes a route."""
    _logger.exception(
        "unhandled_redis_error",
        extra={"err": str(exc), "exc_type": type(exc).__name__},
    )
    return _response(request, 503, "redis unavailable")


async def validation_error_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """422 surfacing Pydantic's per-field errors so clients can fix their payload."""
    if isinstance(exc, RequestValidationError):
        return _response(request, 422, exc.errors())
    return _response(request, 422, str(exc))


async def http_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Pass-through for explicit HTTPException raises (401, 404, etc.)."""
    if isinstance(exc, StarletteHTTPException):
        return _response(request, exc.status_code, exc.detail)
    return _response(request, 500, "internal error")


async def catch_all_handler(request: Request, exc: Exception) -> JSONResponse:
    """Final 500 — log everything, leak nothing."""
    _logger.exception(
        "unhandled_exception",
        extra={"exc_type": type(exc).__name__},
    )
    return _response(request, 500, "internal error")


def register_exception_handlers(app: FastAPI) -> None:
    """Install the four handlers on ``app`` in the documented order."""
    app.add_exception_handler(RedisError, redis_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, catch_all_handler)


__all__ = [
    "catch_all_handler",
    "http_exception_handler",
    "redis_error_handler",
    "register_exception_handlers",
    "validation_error_handler",
]
