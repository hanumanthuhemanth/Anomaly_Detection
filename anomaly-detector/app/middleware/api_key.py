"""ASGI middleware: reject requests missing or with wrong ``Authorization: Bearer <API_KEY>``."""

from __future__ import annotations

import logging
import secrets
from typing import TYPE_CHECKING

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from starlette.requests import Request
    from starlette.responses import Response

_logger = logging.getLogger(__name__)

_BEARER_PREFIX: str = "Bearer "  # case-sensitive per RFC 6750
_DEFAULT_EXEMPT: tuple[str, ...] = ("/health", "/auth/login")


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Bearer-token API-key enforcement.

    Compares the header against the configured key using ``secrets.compare_digest``
    to defend against timing attacks. Paths in ``exempt_paths`` (and any path
    under an exempt prefix ending in ``/``) bypass the check.
    """

    def __init__(
        self,
        app: object,
        api_key: str,
        exempt_paths: Iterable[str] = _DEFAULT_EXEMPT,
    ) -> None:
        """Construct the middleware.

        Args:
            app: The downstream ASGI application.
            api_key: The expected bearer token.
            exempt_paths: Iterable of paths or path prefixes that bypass the check.
                Prefixes are treated as such when they end with ``/``.
        """
        super().__init__(app)  # type: ignore[arg-type]
        if not api_key:
            msg = "ApiKeyMiddleware requires a non-empty api_key"
            raise ValueError(msg)
        self._api_key = api_key
        self._exempt_exact: frozenset[str] = frozenset(
            p for p in exempt_paths if not p.endswith("/")
        )
        self._exempt_prefixes: tuple[str, ...] = tuple(
            p for p in exempt_paths if p.endswith("/")
        )

    def _is_exempt(self, path: str) -> bool:
        """Return True if ``path`` matches an exempt rule (exact or prefix)."""
        if path in self._exempt_exact:
            return True
        return any(path.startswith(prefix) for prefix in self._exempt_prefixes)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Enforce the API key for non-exempt routes."""
        if self._is_exempt(request.url.path):
            return await call_next(request)

        header_value = request.headers.get("authorization", "")
        if not header_value.startswith(_BEARER_PREFIX):
            _logger.warning(
                "api_key_missing",
                extra={"path": request.url.path, "client": _client_host(request)},
            )
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

        token = header_value[len(_BEARER_PREFIX):].strip()
        if not token or not secrets.compare_digest(token, self._api_key):
            _logger.warning(
                "api_key_invalid",
                extra={"path": request.url.path, "client": _client_host(request)},
            )
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

        return await call_next(request)


def _client_host(request: Request) -> str:
    """Best-effort client host extraction (used only for logging)."""
    return request.client.host if request.client is not None else "unknown"


__all__ = ["ApiKeyMiddleware"]
