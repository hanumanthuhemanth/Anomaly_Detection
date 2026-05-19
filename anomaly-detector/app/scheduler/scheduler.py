"""APScheduler wrapper that fires the weekly retrain + nightly retention jobs.

The scheduler is started by the FastAPI lifespan and stopped on exit.
Two cron triggers run inside a single ``AsyncIOScheduler`` instance:

* ``settings.retrain_schedule`` (default ``"0 2 * * 0"`` — Sundays 02:00)
  invokes ``RetrainOrchestrator.run()``.
* ``settings.retention_schedule`` (default ``"0 3 * * *"`` — daily 03:00)
  invokes ``RetentionJob.run()``.

Misfires up to one hour are forgiven; multiple missed runs coalesce
into a single execution. ``max_instances=1`` per job is
belt-and-suspenders with the orchestrator's process-wide
``asyncio.Lock``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

if TYPE_CHECKING:
    from app.scheduler.retention import RetentionJob
    from app.scheduler.retrain_job import RetrainOrchestrator

_logger = logging.getLogger(__name__)

JOB_ID: str = "weekly_retrain"
RETENTION_JOB_ID: str = "nightly_retention"
MISFIRE_GRACE_SEC: int = 3600


class RetrainScheduler:
    """Thin wrapper around AsyncIOScheduler exposing start/stop + manual triggers."""

    def __init__(
        self,
        orchestrator: RetrainOrchestrator,
        cron_expr: str,
        *,
        retention: RetentionJob | None = None,
        retention_cron_expr: str | None = None,
    ) -> None:
        """Build the scheduler with the retrain + (optional) retention crons."""
        self._orchestrator = orchestrator
        self._cron_expr = cron_expr
        self._retention = retention
        self._retention_cron_expr = retention_cron_expr
        self._scheduler = AsyncIOScheduler()
        self._started = False

    @property
    def cron_expr(self) -> str:
        """The retrain cron expression (read-only after construction)."""
        return self._cron_expr

    @property
    def retention_cron_expr(self) -> str | None:
        """The retention cron expression, or None if retention is not wired."""
        return self._retention_cron_expr

    @property
    def is_running(self) -> bool:
        """True iff the underlying AsyncIOScheduler has been started."""
        return self._started

    def start(self) -> None:
        """Register the job(s) + start the scheduler. Idempotent."""
        if self._started:
            return
        self._scheduler.add_job(
            self._run_orchestrator,
            trigger=CronTrigger.from_crontab(self._cron_expr),
            id=JOB_ID,
            replace_existing=True,
            misfire_grace_time=MISFIRE_GRACE_SEC,
            coalesce=True,
            max_instances=1,
        )
        if self._retention is not None and self._retention_cron_expr is not None:
            self._scheduler.add_job(
                self._run_retention,
                trigger=CronTrigger.from_crontab(self._retention_cron_expr),
                id=RETENTION_JOB_ID,
                replace_existing=True,
                misfire_grace_time=MISFIRE_GRACE_SEC,
                coalesce=True,
                max_instances=1,
            )
        self._scheduler.start()
        self._started = True
        _logger.info(
            "retrain_scheduler_started",
            extra={
                "retrain_cron": self._cron_expr,
                "retention_cron": self._retention_cron_expr,
            },
        )

    async def stop(self) -> None:
        """Stop the scheduler. Safe to call before/after start()."""
        if not self._started:
            return
        await asyncio.to_thread(self._scheduler.shutdown, wait=False)
        self._started = False
        _logger.info("retrain_scheduler_stopped")

    async def trigger_now(self) -> None:
        """Run the retrain orchestrator once outside the schedule (admin/testing)."""
        await self._run_orchestrator()

    async def trigger_retention_now(self) -> None:
        """Run the retention job once outside the schedule (admin/testing)."""
        await self._run_retention()

    async def _run_orchestrator(self) -> None:
        try:
            await self._orchestrator.run()
        except Exception:
            _logger.exception("retrain_scheduler_job_failed")

    async def _run_retention(self) -> None:
        if self._retention is None:
            return
        try:
            await self._retention.run()
        except Exception:
            _logger.exception("retention_scheduler_job_failed")


__all__ = ["JOB_ID", "MISFIRE_GRACE_SEC", "RETENTION_JOB_ID", "RetrainScheduler"]
