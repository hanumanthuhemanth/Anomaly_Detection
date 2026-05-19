"""POST /auth/login — verify admin credentials and issue a JWT.

The route uses a constant-time username comparison + bcrypt password verify
and is fronted by a per-IP sliding-window rate limiter (in-process, not
Redis-backed, so a successful or failed login does not pay a network round
trip).
"""

from __future__ import annotations

import logging
import secrets
import time
from collections import deque
from typing import ClassVar

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings
from app.security.jwt import create_access_token
from app.security.passwords import PASSWORD_MAX_LENGTH, verify_password

_logger = logging.getLogger(__name__)


class LoginRateLimiter:
    """Per-IP sliding-window login attempt counter.

    Each call to :meth:`try_acquire` first prunes timestamps older than the
    window, then admits the call if the per-IP deque still has room. The
    deque cap is ``max_attempts + 1`` so a denied attempt does not silently
    drop the oldest legitimate entry.
    """

    _UNKNOWN_IP: ClassVar[str] = "unknown"

    def __init__(self, max_attempts: int, window_sec: float) -> None:
        """Hold the configured limit and an empty per-IP map."""
        if max_attempts < 1:
            msg = "max_attempts must be >= 1"
            raise ValueError(msg)
        if window_sec <= 0:
            msg = "window_sec must be > 0"
            raise ValueError(msg)
        self._max = max_attempts
        self._window = float(window_sec)
        self._attempts: dict[str, deque[float]] = {}

    def try_acquire(self, ip: str | None) -> bool:
        """Return True iff this attempt fits within the per-IP window."""
        key = ip or self._UNKNOWN_IP
        now = time.monotonic()
        cutoff = now - self._window
        dq = self._attempts.get(key)
        if dq is None:
            dq = deque(maxlen=self._max + 1)
            self._attempts[key] = dq
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= self._max:
            return False
        dq.append(now)
        return True

    def reset(self) -> None:
        """Drop all per-IP state. Used by tests; never call in production."""
        self._attempts.clear()


_limiter: LoginRateLimiter | None = None


def get_rate_limiter() -> LoginRateLimiter:
    """Return the process-wide rate limiter, instantiated lazily from settings."""
    global _limiter  # noqa: PLW0603
    if _limiter is None:
        settings = get_settings()
        _limiter = LoginRateLimiter(
            max_attempts=settings.login_rate_limit_max_attempts,
            window_sec=settings.login_rate_limit_window_sec,
        )
    return _limiter


def reset_rate_limiter() -> None:
    """Discard the cached limiter so the next call rebuilds it from settings."""
    global _limiter  # noqa: PLW0603
    _limiter = None


class LoginRequest(BaseModel):
    """Login form body."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)


class LoginResponse(BaseModel):
    """JWT bearer token + expiry hint (seconds)."""

    token: str
    expires_in: int


router = APIRouter(prefix="/auth", tags=["auth"])


def _client_ip(request: Request) -> str | None:
    """Return the request IP, honoring ``X-Forwarded-For`` when settings allow it."""
    settings = get_settings()
    if settings.trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client is not None else None


@router.post(
    "/login",
    response_model=LoginResponse,
    status_code=status.HTTP_200_OK,
)
async def login(request: Request, body: LoginRequest) -> LoginResponse:
    """Verify admin creds and return a fresh JWT.

    Always runs bcrypt verification — even when the username is wrong — so
    the response time is constant and does not leak which field was invalid.
    """
    ip = _client_ip(request)
    limiter = get_rate_limiter()
    if not limiter.try_acquire(ip):
        _logger.warning("login_rate_limit_exceeded", extra={"ip": ip})
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="too many login attempts; try again later",
        )

    settings = get_settings()
    username_match = secrets.compare_digest(body.username, settings.admin_user)
    pwhash = settings.admin_password_hash.get_secret_value()
    password_ok = await verify_password(body.password, pwhash)

    if not (username_match and password_ok):
        _logger.warning(
            "login_failed",
            extra={"ip": ip, "username": body.username},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid credentials",
        )

    token = create_access_token(body.username)
    expires_in = settings.jwt_expiry_hours * 3600
    _logger.info("login_succeeded", extra={"ip": ip, "username": body.username})
    return LoginResponse(token=token, expires_in=expires_in)


__all__ = [
    "LoginRateLimiter",
    "LoginRequest",
    "LoginResponse",
    "get_rate_limiter",
    "reset_rate_limiter",
    "router",
]
