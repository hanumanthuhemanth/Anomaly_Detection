"""Chaos: kill Redis mid-run and assert the detector recovers.

This test brings up the production-shaped docker compose stack
(detector + redis + nginx), pushes events into ``/ingest``, kills the
Redis container for ~30 seconds, restarts it, and verifies:

1. The detector container did not crash (still 200s on /health).
2. Once Redis is back, new ingests succeed again.

The test is heavy (compose, 30s of downtime) and is skipped unless
``CHAOS_TESTS=1`` is set in the environment AND ``docker`` is on PATH.
Run it via:

    CHAOS_TESTS=1 pytest tests/chaos/test_redis_kill.py -m chaos -v

The Phase 8 GitLab CI pipeline wires this as a manual job; locally an
operator runs it before a release tag to confirm Redis-kill survival
hasn't regressed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = pytest.mark.chaos


_REPO_ROOT: Path = Path(__file__).resolve().parents[2]
_COMPOSE_FILE: Path = _REPO_ROOT / "docker-compose.yml"
_REDIS_SERVICE: str = "redis"
_DETECTOR_SERVICE: str = "anomaly-detector"
_DOWNTIME_SEC: float = 30.0
_DETECTOR_READY_TIMEOUT_SEC: float = 60.0
_PROBE_INTERVAL_SEC: float = 1.0


def _docker_available() -> bool:
    return (
        shutil.which("docker") is not None
        and os.environ.get("CHAOS_TESTS") == "1"
        and _COMPOSE_FILE.exists()
    )


pytestmark = [
    pytest.mark.chaos,
    pytest.mark.skipif(
        not _docker_available(),
        reason="CHAOS_TESTS=1 + docker + docker-compose.yml required",
    ),
]


def _compose(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["docker", "compose", "-f", str(_COMPOSE_FILE), *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _wait_for_health(detector_url: str, timeout: float) -> None:
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout
    last_err: str | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{detector_url}/health", timeout=2) as resp:  # noqa: S310
                if resp.status == 200:  # noqa: PLR2004
                    return
        except urllib.error.URLError as exc:
            last_err = str(exc)
        time.sleep(_PROBE_INTERVAL_SEC)
    msg = f"detector /health never returned 200 within {timeout}s (last err: {last_err})"
    raise RuntimeError(msg)


@pytest.fixture(scope="module")
def compose_stack() -> Generator[str, None, None]:
    """Bring up the compose stack; tear down on exit."""
    detector_url = os.environ.get("DETECTOR_URL", "http://localhost:8000")
    up = _compose("up", "-d", "--build")
    if up.returncode != 0:
        pytest.fail(f"compose up failed: {up.stderr}")
    try:
        _wait_for_health(detector_url, _DETECTOR_READY_TIMEOUT_SEC)
        yield detector_url
    finally:
        _compose("down", "-v")


def _post_ingest(detector_url: str, count: int) -> int:
    """POST `count` synthetic events; return number accepted by the server."""
    import json
    import urllib.request

    payload = [
        {
            "timestamp": "2026-05-19T10:00:00+00:00",
            "level": "INFO",
            "service": "chaos-test",
            "message": f"chaos event {i}",
        }
        for i in range(count)
    ]
    body = json.dumps(payload).encode()
    req = urllib.request.Request(  # noqa: S310
        f"{detector_url}/ingest",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('API_KEY', '')}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310
            data = json.loads(resp.read().decode())
            return int(data.get("accepted", 0))
    except Exception:
        return 0


def test_detector_survives_redis_kill(compose_stack: str) -> None:
    detector_url = compose_stack

    # 1. Baseline: post and confirm acceptance.
    assert _post_ingest(detector_url, count=20) == 20

    # 2. Kill Redis.
    stop = _compose("stop", _REDIS_SERVICE)
    assert stop.returncode == 0, stop.stderr
    time.sleep(_DOWNTIME_SEC)

    # 3. Detector container still running — /health remains reachable
    #    (it should return 'degraded' but NOT crash).
    import urllib.request

    with urllib.request.urlopen(f"{detector_url}/health", timeout=5) as resp:  # noqa: S310
        assert resp.status == 200

    # 4. Restart Redis.
    start = _compose("start", _REDIS_SERVICE)
    assert start.returncode == 0, start.stderr
    _wait_for_health(detector_url, _DETECTOR_READY_TIMEOUT_SEC)

    # 5. New ingests succeed again.
    assert _post_ingest(detector_url, count=20) == 20
