"""JWT encode/decode helpers for the dashboard auth flow.

HS256 only. Tokens carry ``sub``, ``iat``, ``exp``, ``jti``, ``iss`` claims.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from jose.exceptions import ExpiredSignatureError

from app.config import get_settings

_logger = logging.getLogger(__name__)

_ALGORITHM: str = "HS256"
_ISSUER: str = "anomaly-detector"

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


class JwtError(Exception):
    """Base exception for any JWT failure surfaced to callers."""


class JwtExpiredError(JwtError):
    """Raised when the token signature is valid but the token has expired."""


class JwtInvalidError(JwtError):
    """Raised for any other JWT failure (bad signature, malformed, wrong issuer)."""


# Backwards-friendly aliases for shorter call sites.
JwtExpired = JwtExpiredError
JwtInvalid = JwtInvalidError


def create_access_token(subject: str, expires_in_hours: int | None = None) -> str:
    """Build a signed JWT for ``subject``.

    Args:
        subject: Typically the admin username; embedded as ``sub``.
        expires_in_hours: Override the default expiry (settings.jwt_expiry_hours).

    Returns:
        The signed compact JWT.
    """
    settings = get_settings()
    expiry_hours = expires_in_hours if expires_in_hours is not None else settings.jwt_expiry_hours
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=expiry_hours)).timestamp()),
        "jti": uuid.uuid4().hex,
        "iss": _ISSUER,
    }
    return jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and verify a JWT.

    Raises:
        JwtExpired: When the token signature is valid but the token has expired.
        JwtInvalid: For any other validation failure.
    """
    settings = get_settings()
    try:
        decoded = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[_ALGORITHM],
            issuer=_ISSUER,
            options={"verify_aud": False},
        )
    except ExpiredSignatureError as exc:
        raise JwtExpired(str(exc)) from exc
    except JWTError as exc:
        raise JwtInvalid(str(exc)) from exc
    # jose's `require` option is not consistently enforced across versions; verify manually.
    for required in ("sub", "iat", "exp", "iss"):
        if required not in decoded:
            msg = f"missing required claim: {required}"
            raise JwtInvalid(msg)
    return decoded


async def get_current_user(token: str | None = Depends(oauth2_scheme)) -> str:
    """FastAPI dependency that returns the JWT subject or raises 401."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_access_token(token)
    except JwtExpired as exc:
        _logger.info("jwt_expired", extra={"err": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except JwtInvalid as exc:
        _logger.warning("jwt_invalid", extra={"err": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token subject",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return subject


__all__ = [
    "JwtError",
    "JwtExpired",
    "JwtExpiredError",
    "JwtInvalid",
    "JwtInvalidError",
    "create_access_token",
    "decode_access_token",
    "get_current_user",
    "oauth2_scheme",
]
