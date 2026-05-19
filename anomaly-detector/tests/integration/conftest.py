"""Pytest config local to integration tests.

The top-level ``tests/conftest.py`` provides ``fake_redis``, ``env_overrides``,
and the deterministic-seed autouse fixture. This file exists so the plan's
T1.17 layout is reflected on disk and gives a stable home for any
integration-only fixtures we add later (real-app builders, lifespan helpers).
"""

from __future__ import annotations

import pytest


@pytest.fixture
def integration_marker() -> str:
    """Sentinel fixture confirming integration conftest is wired in."""
    return "integration"
