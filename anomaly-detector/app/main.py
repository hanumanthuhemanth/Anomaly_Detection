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

# Configure structlog + stdlib logging FIRST so every subsequent import
# (lifespan, dashboard routers, etc.) picks up the JSON handler.
from app.config import get_settings
from app.logging_config import configure_logging, request_id_var  # noqa: F401

configure_logging(get_settings())

from fastapi import FastAPI  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from redis.exceptions import RedisError  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402
from starlette.types import Scope  # noqa: E402

from app.dashboard.alerts_router import router as alerts_router  # noqa: E402
from app.dashboard.auth_router import router as auth_router  # noqa: E402
from app.dashboard.model_router import router as model_router  # noqa: E402
from app.dashboard.stats_router import router as stats_router  # noqa: E402
from app.health import router as health_router  # noqa: E402
from app.ingest.router import router as ingest_router  # noqa: E402
from app.lifespan import lifespan  # noqa: E402
from app.middleware.api_key import ApiKeyMiddleware  # noqa: E402
from app.middleware.ip_allowlist import IpAllowlistMiddleware  # noqa: E402
from app.middleware.request_id import RequestIdMiddleware  # noqa: E402

if TYPE_CHECKING:
    from fastapi import Request
    from starlette.responses import Response

_logger = logging.getLogger(__name__)


_HTTP_NOT_FOUND: int = 404


class _SpaStaticFiles(StaticFiles):
    """StaticFiles that falls back to ``index.html`` on a missing path.

    Without this, refreshing a deep SPA route like ``/dashboard/alerts/<id>``
    after the bundle has loaded returns a 404 — only the literal
    ``/dashboard/`` directory request hits index.html with stock
    ``html=True``. The fall-through preserves API precedence because the
    static mount is registered after the dashboard API routers.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve the requested path; fall back to index.html on 404."""
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == _HTTP_NOT_FOUND:
                return await super().get_response("index.html", scope)
            raise


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="anomaly-detector",
        version=settings.app_version,
        lifespan=lifespan,
    )

    # ── Middleware (registered outer-first; runs in reverse for requests) ──
    # RequestIdMiddleware is OUTERMOST so every nested middleware + handler
    # sees the same request_id in its structured log records.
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
    app.add_middleware(RequestIdMiddleware)

    # ── Routers ────────────────────────────────────────────────────────────
    # API routes registered before the static SPA mount so the dashboard API
    # paths take precedence over the catch-all index.html.
    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(auth_router)
    app.include_router(alerts_router)
    app.include_router(stats_router)
    app.include_router(model_router)

    # ── SPA static files ───────────────────────────────────────────────────
    # ``check_dir=False`` so the app still starts before T6.21 produces the
    # frontend build; once the dist exists, /dashboard/ serves index.html.
    # The custom subclass falls back to index.html on 404 so client-side
    # routes (e.g. /dashboard/alerts/<id>) survive a page refresh.
    app.mount(
        "/dashboard",
        _SpaStaticFiles(
            directory=str(settings.frontend_dist_dir),
            html=True,
            check_dir=False,
        ),
        name="dashboard-spa",
    )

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
