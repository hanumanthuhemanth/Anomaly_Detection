"""APScheduler wrapper that fires the weekly retrain job.

The scheduler is started by the FastAPI lifespan and stopped on exit.
``settings.retrain_schedule`` drives the cron trigger (default
``"0 2 * * 0"`` — Sundays at 02:00 UTC). Misfires up to one hour are
forgiven; multiple missed runs coalesce into a single execution per
the spec.

Concurrency: ``RetrainOrchestrator`` already holds a process-wide
asyncio.Lock so adding ``max_instances=1`` here is belt-and-suspenders
— APScheduler also refuses to start a second copy.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

if TYPE_CHECKING:
    from app.scheduler.retrain_job import RetrainOrchestrator

_logger = logging.getLogger(__name__)

JOB_ID: str = "weekly_retrain"
MISFIRE_GRACE_SEC: int = 3600


class RetrainScheduler:
    """Thin wrapper around AsyncIOScheduler exposing start/stop + manual trigger."""

    def __init__(self, orchestrator: RetrainOrchestrator, cron_expr: str) -> None:
        """Build the scheduler with a CronTrigger parsed from ``cron_expr``."""
        self._orchestrator = orchestrator
        self._cron_expr = cron_expr
        self._scheduler = AsyncIOScheduler()
        self._started = False

    @property
    def cron_expr(self) -> str:
        """The cron expression backing the trigger (read-only after construction)."""
        return self._cron_expr

    @property
    def is_running(self) -> bool:
        """True iff the underlying AsyncIOScheduler has been started."""
        return self._started

    def start(self) -> None:
        """Register the job + start the scheduler. Idempotent."""
        if self._started:
            return
        trigger = CronTrigger.from_crontab(self._cron_expr)
        self._scheduler.add_job(
            self._run_orchestrator,
            trigger=trigger,
            id=JOB_ID,
            replace_existing=True,
            misfire_grace_time=MISFIRE_GRACE_SEC,
            coalesce=True,
            max_instances=1,
        )
        self._scheduler.start()
        self._started = True
        _logger.info(
            "retrain_scheduler_started",
            extra={"cron": self._cron_expr, "job_id": JOB_ID},
        )

    async def stop(self) -> None:
        """Stop the scheduler. Safe to call before/after start()."""
        if not self._started:
            return
        await asyncio.to_thread(self._scheduler.shutdown, wait=False)
        self._started = False
        _logger.info("retrain_scheduler_stopped")

    async def trigger_now(self) -> None:
        """Run the orchestrator once outside the schedule (admin/testing)."""
        await self._run_orchestrator()

    async def _run_orchestrator(self) -> None:
        try:
            await self._orchestrator.run()
        except Exception:
            _logger.exception("retrain_scheduler_job_failed")


__all__ = ["JOB_ID", "MISFIRE_GRACE_SEC", "RetrainScheduler"]
