#!/usr/bin/env python
"""Generate a bcrypt password hash suitable for ``ADMIN_PASSWORD_HASH`` in .env.

Usage:
    python scripts/hash_password.py

Reads the password from stdin (no echo when run from a TTY) and prints the
resulting hash. The original password never appears in any log or output.
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path


def _load_hasher() -> object:
    """Lazy-import hash_password so this script works before the package is installed."""
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from app.security.passwords import hash_password

    return hash_password


def main() -> int:
    """Read a password (twice for confirmation) and print its bcrypt hash."""
    hash_password = _load_hasher()
    try:
        first = getpass.getpass("Password: ")
        second = getpass.getpass("Confirm:  ")
    except (EOFError, KeyboardInterrupt):
        print("\naborted", file=sys.stderr)
        return 130

    if not first:
        print("error: empty password", file=sys.stderr)
        return 2
    if first != second:
        print("error: passwords do not match", file=sys.stderr)
        return 2

    try:
        digest = hash_password(first)  # type: ignore[operator]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
