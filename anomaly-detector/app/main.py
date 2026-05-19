"""FastAPI application entry point.

Middleware order (outer to inner):
    1. IpAllowlistMiddleware (defense in depth; nginx also enforces)
    2. ApiKeyMiddleware (bearer-token check)

Routers:
    - /health  (exempt from auth)
    - /ingest  (POST, auth-gated)

Background tasks wired in by the lifespan context manager (see app.lifespan).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.health import router as health_router
from app.ingest.router import router as ingest_router
from app.lifespan import lifespan
from app.middleware.api_key import ApiKeyMiddleware
from app.middleware.ip_allowlist import IpAllowlistMiddleware

if TYPE_CHECKING:
    from fastapi import Request

_logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="anomaly-detector",
        version=settings.app_version,
        lifespan=lifespan,
    )

    # ── Middleware (registered outer-first; runs in reverse for requests) ──
    app.add_middleware(
        ApiKeyMiddleware,
        api_key=settings.api_key.get_secret_value(),
        exempt_paths=("/health", "/auth/login", "/dashboard", "/dashboard/"),
    )
    app.add_middleware(
        IpAllowlistMiddleware,
        allowed_ips=list(settings.allowed_ips),
        trust_forwarded_for=settings.trust_forwarded_for,
    )

    # ── Routers ────────────────────────────────────────────────────────────
    app.include_router(health_router)
    app.include_router(ingest_router)

    # ── Exception handlers ────────────────────────────────────────────────
    @app.exception_handler(RedisError)
    async def _redis_error_handler(_request: Request, exc: RedisError) -> JSONResponse:
        _logger.exception("unhandled_redis_error", extra={"err": str(exc)})
        return JSONResponse(
            status_code=503,
            content={"detail": "redis unavailable"},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # FastAPI default is fine but we want to keep payload sanitized.
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(Exception)
    async def _catch_all(_request: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback but never expose internals to the client.
        _logger.exception("unhandled_exception", extra={"type": type(exc).__name__})
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    return app


app: FastAPI = create_app()


__all__ = ["app", "create_app"]
