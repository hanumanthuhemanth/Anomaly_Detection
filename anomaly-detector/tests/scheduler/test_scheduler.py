"""Tests for the APScheduler wrapper that fires the weekly retrain job."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from apscheduler.triggers.cron import CronTrigger

from app.scheduler.retrain_log import RetrainLogEntry, RetrainOutcome
from app.scheduler.scheduler import JOB_ID, MISFIRE_GRACE_SEC, RetrainScheduler


class _FakeOrchestrator:
    def __init__(self) -> None:
        self.run = AsyncMock(return_value=_dummy_entry())


def _dummy_entry() -> RetrainLogEntry:
    from datetime import UTC, datetime

    return RetrainLogEntry(
        date=datetime.now(tz=UTC),
        model_version=None,
        prev_version="seed.pt",
        logs_used=0,
        human_labels_used=0,
        auto_labels_used=0,
        far_before=0.0,
        far_after=0.0,
        threshold_before=0.85,
        threshold_after=0.85,
        training_duration_mins=0.0,
        outcome=RetrainOutcome.SKIPPED_INSUFFICIENT_DATA,
    )


@pytest.fixture
def orchestrator() -> _FakeOrchestrator:
    return _FakeOrchestrator()


@pytest.fixture
async def scheduler(orchestrator: _FakeOrchestrator) -> RetrainScheduler:
    return RetrainScheduler(orchestrator, "0 2 * * 0")  # type: ignore[arg-type]


def test_construction_keeps_cron_readable(scheduler: RetrainScheduler) -> None:
    assert scheduler.cron_expr == "0 2 * * 0"
    assert scheduler.is_running is False


async def test_start_registers_job_with_required_settings(
    scheduler: RetrainScheduler,
) -> None:
    scheduler.start()
    try:
        # APScheduler exposes the job we added; verify its settings.
        job = scheduler._scheduler.get_job(JOB_ID)  # type: ignore[attr-defined]
        assert job is not None
        assert job.misfire_grace_time == MISFIRE_GRACE_SEC
        assert job.coalesce is True
        assert isinstance(job.trigger, CronTrigger)
        assert job.max_instances == 1
        assert scheduler.is_running is True
    finally:
        await scheduler.stop()


async def test_start_is_idempotent(scheduler: RetrainScheduler) -> None:
    scheduler.start()
    try:
        scheduler.start()  # second call must not double-register
        jobs = scheduler._scheduler.get_jobs()  # type: ignore[attr-defined]
        assert len([j for j in jobs if j.id == JOB_ID]) == 1
    finally:
        await scheduler.stop()


async def test_stop_safe_before_start(scheduler: RetrainScheduler) -> None:
    await scheduler.stop()
    assert scheduler.is_running is False


async def test_stop_after_start_marks_not_running(scheduler: RetrainScheduler) -> None:
    scheduler.start()
    await scheduler.stop()
    assert scheduler.is_running is False


async def test_trigger_now_invokes_orchestrator(
    scheduler: RetrainScheduler,
    orchestrator: _FakeOrchestrator,
) -> None:
    await scheduler.trigger_now()
    orchestrator.run.assert_awaited_once()


async def test_inner_job_swallows_orchestrator_exceptions(
    scheduler: RetrainScheduler,
    orchestrator: _FakeOrchestrator,
) -> None:
    """A run-time exception must not propagate out of the scheduled callback."""
    orchestrator.run.side_effect = RuntimeError("boom")
    # _run_orchestrator returns None and logs; should not raise.
    await scheduler._run_orchestrator()  # type: ignore[attr-defined]


async def test_invalid_cron_expression_rejected_on_start() -> None:
    s = RetrainScheduler(_FakeOrchestrator(), "not a cron")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Wrong number of fields"):
        s.start()


async def test_real_scheduler_fires_when_job_runs_now(
    orchestrator: _FakeOrchestrator,
) -> None:
    """Wire a real AsyncIOScheduler with a near-future date trigger and
    confirm the orchestrator is invoked."""
    from datetime import UTC, datetime, timedelta

    from apscheduler.triggers.date import DateTrigger

    sched = RetrainScheduler(orchestrator, "0 2 * * 0")  # type: ignore[arg-type]
    sched.start()
    try:
        sched._scheduler.add_job(  # type: ignore[attr-defined]
            sched._run_orchestrator,  # type: ignore[attr-defined]
            trigger=DateTrigger(
                run_date=datetime.now(tz=UTC) + timedelta(milliseconds=100),
            ),
            id="one_shot",
        )
        await asyncio.sleep(0.4)
        orchestrator.run.assert_awaited()
    finally:
        await sched.stop()
