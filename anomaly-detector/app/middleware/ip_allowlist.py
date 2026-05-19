"""ASGI middleware: reject requests whose client IP is not in the configured allowlist."""

from __future__ import annotations

import ipaddress
import logging
from typing import TYPE_CHECKING

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from starlette.requests import Request
    from starlette.responses import Response

_logger = logging.getLogger(__name__)

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network


class IpAllowlistMiddleware(BaseHTTPMiddleware):
    """Reject clients whose IP is not in the allowlist.

    If the allowlist is empty, the middleware is permissive (a single startup
    WARNING is emitted in that case). When ``trust_forwarded_for`` is True the
    leftmost ``X-Forwarded-For`` value is used, falling back to the socket peer
    when the header is absent or malformed.
    """

    _warned_empty: bool = False  # class-level so we only warn once per process

    def __init__(
        self,
        app: object,
        allowed_ips: Iterable[str],
        *,
        trust_forwarded_for: bool = False,
    ) -> None:
        """Build the middleware. Invalid allowlist entries raise at construction time."""
        super().__init__(app)  # type: ignore[arg-type]
        self._networks: list[_Network] = [
            ipaddress.ip_network(entry, strict=False) for entry in allowed_ips
        ]
        self._trust_forwarded_for = trust_forwarded_for
        if not self._networks and not IpAllowlistMiddleware._warned_empty:
            _logger.warning("ip_allowlist_empty_permissive_mode")
            IpAllowlistMiddleware._warned_empty = True

    def _extract_client_ip(self, request: Request) -> str | None:
        """Return the source IP we'll evaluate against the allowlist."""
        if self._trust_forwarded_for:
            forwarded = request.headers.get("x-forwarded-for")
            if forwarded:
                # Leftmost entry is the original client per de-facto convention.
                return forwarded.split(",")[0].strip()
        return request.client.host if request.client is not None else None

    def _is_allowed(self, raw_ip: str) -> bool:
        """Return True iff raw_ip parses to an IP within any allowlist network."""
        try:
            address = ipaddress.ip_address(raw_ip)
        except ValueError:
            _logger.warning("ip_allowlist_unparseable_client_ip", extra={"raw_ip": raw_ip})
            return False
        return any(address in network for network in self._networks)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Enforce the allowlist for every request."""
        if not self._networks:
            return await call_next(request)

        raw_ip = self._extract_client_ip(request)
        if raw_ip is None or not self._is_allowed(raw_ip):
            _logger.warning(
                "ip_not_allowed",
                extra={"path": request.url.path, "raw_ip": raw_ip},
            )
            return JSONResponse(status_code=403, content={"detail": "IP not allowed"})

        return await call_next(request)


__all__ = ["IpAllowlistMiddleware"]
