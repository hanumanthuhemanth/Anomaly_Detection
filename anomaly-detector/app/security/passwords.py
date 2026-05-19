"""bcrypt password hashing and verification.

Verification is wrapped in ``asyncio.to_thread`` because bcrypt is CPU-bound
and would otherwise block the event loop.
"""

from __future__ import annotations

import asyncio
import logging

from passlib.context import CryptContext

_logger = logging.getLogger(__name__)

PASSWORD_MAX_LENGTH: int = 128

# bcrypt's underlying truncation at 72 bytes is well-known; we cap inputs at
# 128 chars (well above 72) so behavior is consistent and predictable.
_crypt_context = CryptContext(schemes=["bcrypt"], deprecated="auto", bcrypt__rounds=12)


def _validate_password(plaintext: str) -> None:
    """Raise ValueError when ``plaintext`` violates the documented limits."""
    if len(plaintext) > PASSWORD_MAX_LENGTH:
        msg = f"password exceeds maximum allowed length of {PASSWORD_MAX_LENGTH} chars"
        raise ValueError(msg)


def hash_password(plaintext: str) -> str:
    """Synchronously hash ``plaintext`` with bcrypt (cost factor 12).

    Use in CLI/admin scripts only. For server hot paths use ``verify_password``.
    """
    _validate_password(plaintext)
    return _crypt_context.hash(plaintext)


async def verify_password(plaintext: str, hashed: str) -> bool:
    """Return True iff ``plaintext`` verifies against ``hashed``.

    Runs the bcrypt check on a thread to keep the event loop responsive.
    Empty plaintext returns False without invoking bcrypt.
    """
    if not plaintext:
        return False
    try:
        _validate_password(plaintext)
    except ValueError:
        _logger.warning("password_too_long")
        return False
    try:
        return await asyncio.to_thread(_crypt_context.verify, plaintext, hashed)
    except ValueError:
        # passlib raises ValueError on malformed hash; treat as "no match".
        _logger.warning("password_verify_malformed_hash")
        return False


__all__ = ["PASSWORD_MAX_LENGTH", "hash_password", "verify_password"]
