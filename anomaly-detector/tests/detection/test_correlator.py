"""Tests for the Correlator — pairs log+funnel alerts within a 2-min window.

Covers T4.9: synthetic both-fire produces a correlated alert; only-log emits
no correlation; window expiration prunes stale entries; already-correlated
alerts pass through unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from app.detection.alert import Alert, AlertType
from app.detection.correlator import (
    CONFIDENCE_BUMP,
    CORRELATION_WINDOW_SEC,
    Correlator,
)
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


def _alert(
    *,
    a_type: AlertType,
    service: str,
    timestamp: datetime,
    score: float = 0.9,
    funnel_breakdown: dict[str, float] | None = None,
    sample_logs: list[str] | None = None,
) -> Alert:
    a = Alert.from_score(
        type=a_type,
        service=service,
        score=score,
        description=f"{a_type} on {service}",
        timestamp=timestamp,
        sample_logs=sample_logs or [f"err on {service}"],
        funnel_breakdown=funnel_breakdown or ({"purchase": 1.0} if a_type == "funnel" else None),
        model_version="test-v1",
    )
    assert a is not None
    return a


async def _run_until_drained(
    correlator: Correlator,
    in_q: asyncio.Queue[Alert],
    *,
    timeout: float = 2.0,
) -> None:
    """Run the correlator until ``in_q`` is empty + brief settle."""
    task = asyncio.create_task(correlator.run())
    try:
        await asyncio.wait_for(in_q.join() if hasattr(in_q, "join") else asyncio.sleep(0), timeout)
    except (TimeoutError, AttributeError):
        pass
    await asyncio.sleep(timeout)
    await correlator.stop()
    try:
        await asyncio.wait_for(task, timeout=2.0)
    except TimeoutError:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


@pytest.fixture
def alert_store(fake_redis: FakeRedis, tmp_path: Path) -> AlertStore:
    """SqliteArchive auto-creates its schema on first call; no init needed."""
    archive = SqliteArchive(tmp_path / "alerts.db")
    return AlertStore(_wrap(fake_redis), archive)


# ─── only-log: no correlation, original passes through ─────────────────────────


async def test_only_log_alert_passes_through_without_correlation(
    alert_store: AlertStore,
) -> None:
    in_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    out_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    correlator = Correlator(alert_store=alert_store, in_queue=in_q, out_queue=out_q)

    log_alert = _alert(a_type="log", service="payment", timestamp=datetime.now(tz=UTC))
    await in_q.put(log_alert)
    await _run_until_drained(correlator, in_q, timeout=0.5)

    assert out_q.qsize() == 1
    out = out_q.get_nowait()
    assert out.type == "log"
    assert out.id == log_alert.id


# ─── log + funnel within window → correlated alert ─────────────────────────────


async def test_log_and_funnel_within_window_emits_correlated(
    alert_store: AlertStore,
) -> None:
    in_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    out_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    correlator = Correlator(alert_store=alert_store, in_queue=in_q, out_queue=out_q)

    base = datetime.now(tz=UTC)
    log_alert = _alert(a_type="log", service="payment", timestamp=base, score=0.85)
    # Funnel detector emits with service='funnel' per the production code.
    funnel_alert = _alert(
        a_type="funnel",
        service="funnel",
        timestamp=base + timedelta(seconds=10),
        score=0.9,
    )
    await in_q.put(log_alert)
    await in_q.put(funnel_alert)
    await _run_until_drained(correlator, in_q, timeout=0.8)

    types_out = []
    while not out_q.empty():
        types_out.append(out_q.get_nowait().type)
    # At least one correlated alert must have been emitted.
    assert "correlated" in types_out


async def test_correlated_alert_bumps_confidence(
    alert_store: AlertStore,
) -> None:
    in_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    out_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    correlator = Correlator(alert_store=alert_store, in_queue=in_q, out_queue=out_q)

    base = datetime.now(tz=UTC)
    await in_q.put(_alert(a_type="log", service="payment", timestamp=base, score=0.80))
    await in_q.put(
        _alert(a_type="funnel", service="funnel", timestamp=base, score=0.82),
    )
    await _run_until_drained(correlator, in_q, timeout=0.8)

    correlated = None
    while not out_q.empty():
        a = out_q.get_nowait()
        if a.type == "correlated":
            correlated = a
            break
    assert correlated is not None
    # score = min(1.0, max(0.80, 0.82) + 0.05) == 0.87 (within float noise)
    assert correlated.score == pytest.approx(0.82 + CONFIDENCE_BUMP, abs=1e-6)


# ─── correlated input passes through unchanged ─────────────────────────────────


async def test_already_correlated_alert_passes_through(
    alert_store: AlertStore,
) -> None:
    in_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    out_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    correlator = Correlator(alert_store=alert_store, in_queue=in_q, out_queue=out_q)

    pre_correlated = _alert(
        a_type="correlated",
        service="payment",
        timestamp=datetime.now(tz=UTC),
        score=0.95,
    )
    await in_q.put(pre_correlated)
    await _run_until_drained(correlator, in_q, timeout=0.5)

    assert out_q.qsize() == 1
    out = out_q.get_nowait()
    assert out.type == "correlated"
    assert out.id == pre_correlated.id


# ─── window expiration ─────────────────────────────────────────────────────────


async def test_alerts_outside_window_do_not_correlate(
    alert_store: AlertStore,
) -> None:
    in_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    out_q: asyncio.Queue[Alert] = asyncio.Queue(maxsize=10)
    # Tighten window to 10s so we can simulate "outside window".
    correlator = Correlator(
        alert_store=alert_store,
        in_queue=in_q,
        out_queue=out_q,
        window_sec=10,
    )

    base = datetime.now(tz=UTC)
    await in_q.put(_alert(a_type="log", service="payment", timestamp=base))
    # Funnel alert 5 minutes later — far outside the 10s window.
    await in_q.put(
        _alert(
            a_type="funnel",
            service="funnel",
            timestamp=base + timedelta(minutes=5),
        ),
    )
    await _run_until_drained(correlator, in_q, timeout=0.8)

    # Both alerts should appear in the output untouched; NO correlated alert.
    types_out = []
    while not out_q.empty():
        types_out.append(out_q.get_nowait().type)
    assert "correlated" not in types_out


# ─── constants guard ───────────────────────────────────────────────────────────


def test_module_constants_are_in_expected_range() -> None:
    assert CORRELATION_WINDOW_SEC == 120
    assert 0.0 < CONFIDENCE_BUMP <= 0.1
