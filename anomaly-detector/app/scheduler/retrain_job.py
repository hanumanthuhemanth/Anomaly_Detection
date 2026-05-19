"""End-to-end weekly retrain orchestrator.

Ties together the per-step components from T7.1-T7.4:

    1. AutoLabeler.label_unlabeled(now)        — weak supervision
    2. FineTuner.fine_tune(now)                — customer-layer training
    3. compare candidate FAR to incumbent FAR  — guard against regression
    4. ModelVersionStore.save + Predictor.hot_swap (when improved)
    5. ThresholdTuner.tune(now)                — persist new global threshold
    6. RetrainLogWriter.append(entry)          — durable audit record
    7. On exception: same audit record (outcome=failed) + email admin

The whole pass is serialized by a process-wide ``_RUN_LOCK`` so the
APScheduler firing and a manual ``python -m`` invocation cannot race.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.vocab import Vocab

from app.alerting.dedup import AlertCooldown
from app.alerting.email_alerting import EmailAlerter
from app.config import get_settings
from app.detection.alert import Alert
from app.detection.statistical_fallback import StatisticalFallback
from app.models.fine_tuner import FineTuner
from app.models.predictor import Predictor
from app.models.versioning import ModelVersionStore
from app.scheduler.auto_labeler import AutoLabeler
from app.scheduler.retrain_log import RetrainLogEntry, RetrainLogWriter, RetrainOutcome
from app.scheduler.threshold_tuner import ThresholdTuner
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from app.config import Settings

_logger = logging.getLogger(__name__)

# Single process-wide lock — APScheduler + manual triggers cannot interleave.
_RUN_LOCK: asyncio.Lock = asyncio.Lock()

_LOOKBACK_MERGE_HOT: int = 1_000
_LOOKBACK_MERGE_COLD: int = 10_000


class RetrainOrchestrator:
    """Coordinates one end-to-end weekly retrain pass."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        predictor: Predictor,
        redis: RedisClient,
        store: AlertStore,
        archive: SqliteArchive,
        version_store: ModelVersionStore,
        vocab: Vocab,
        parser: Drain3Parser,
        email_alerter: EmailAlerter,
        log_writer: RetrainLogWriter,
        settings: Settings,
        fine_tuner: FineTuner | None = None,
        auto_labeler: AutoLabeler | None = None,
        threshold_tuner: ThresholdTuner | None = None,
    ) -> None:
        """Wire dependencies; sub-components fall back to default factories."""
        self._predictor = predictor
        self._redis = redis
        self._store = store
        self._archive = archive
        self._version_store = version_store
        self._vocab = vocab
        self._parser = parser
        self._email_alerter = email_alerter
        self._log_writer = log_writer
        self._settings = settings
        self._auto_labeler = auto_labeler or AutoLabeler(redis, store, archive, settings)
        self._threshold_tuner = threshold_tuner or ThresholdTuner(
            redis,
            store,
            archive,
            settings,
        )
        self._fine_tuner = fine_tuner or FineTuner(
            predictor=predictor,
            redis=redis,
            vocab=vocab,
            parser=parser,
            settings=settings,
        )

    async def run(self, *, now: datetime | None = None) -> RetrainLogEntry:
        """Run one full retrain pass; serialized across the process via lock."""
        moment = now if now is not None else datetime.now(tz=UTC)
        async with _RUN_LOCK:
            return await self._run_locked(moment)

    async def _run_locked(self, now: datetime) -> RetrainLogEntry:
        prev_version = self._predictor.version
        persisted = await self._threshold_tuner.load_persisted()
        threshold_before = persisted if persisted is not None else self._threshold_tuner.current
        start = time.monotonic()
        try:
            entry = await self._happy_path(
                now=now,
                start=start,
                prev_version=prev_version,
                threshold_before=threshold_before,
            )
        except Exception as exc:  # noqa: BLE001  (the orchestrator MUST recover)
            return await self._record_failure(
                exc,
                now=now,
                start=start,
                prev_version=prev_version,
                threshold_before=threshold_before,
            )
        return entry

    async def _happy_path(
        self,
        *,
        now: datetime,
        start: float,
        prev_version: str,
        threshold_before: float,
    ) -> RetrainLogEntry:
        auto_count = await self._auto_labeler.label_unlabeled(now=now)
        human_label_count = await self._count_human_labels(now)

        state_dict, metrics = await self._fine_tuner.fine_tune(
            now=now,
            threshold=threshold_before,
        )

        new_version: str | None = None
        if metrics.skipped:
            outcome = RetrainOutcome.SKIPPED_INSUFFICIENT_DATA
        elif metrics.far_after >= metrics.far_before:
            outcome = RetrainOutcome.SKIPPED_NO_IMPROVEMENT
        else:
            if state_dict is None:
                msg = "fine-tuner produced no state_dict despite skipped=False"
                raise RuntimeError(msg)
            new_version = await self._version_store.save(state_dict, label="weekly")
            await self._predictor.hot_swap(state_dict, new_version)
            outcome = RetrainOutcome.SUCCESS

        threshold_after = await self._threshold_tuner.tune(now=now)
        duration_min = (time.monotonic() - start) / 60.0

        entry = RetrainLogEntry(
            date=now,
            model_version=new_version,
            prev_version=prev_version,
            logs_used=metrics.samples_used,
            human_labels_used=human_label_count,
            auto_labels_used=auto_count,
            far_before=metrics.far_before,
            far_after=metrics.far_after,
            threshold_before=threshold_before,
            threshold_after=threshold_after,
            training_duration_mins=duration_min,
            outcome=outcome,
        )
        await self._log_writer.append(entry)
        _logger.info(
            "retrain_orchestrator_done",
            extra={
                "outcome": outcome,
                "new_version": new_version,
                "duration_min": duration_min,
            },
        )
        return entry

    async def _record_failure(
        self,
        exc: Exception,
        *,
        now: datetime,
        start: float,
        prev_version: str,
        threshold_before: float,
    ) -> RetrainLogEntry:
        duration_min = (time.monotonic() - start) / 60.0
        _logger.exception("retrain_orchestrator_failed")
        entry = RetrainLogEntry(
            date=now,
            model_version=None,
            prev_version=prev_version,
            logs_used=0,
            human_labels_used=0,
            auto_labels_used=0,
            far_before=0.0,
            far_after=0.0,
            threshold_before=threshold_before,
            threshold_after=threshold_before,
            training_duration_mins=duration_min,
            outcome=RetrainOutcome.FAILED,
            error=f"{type(exc).__name__}: {exc!s}"[:500],
        )
        try:
            await self._log_writer.append(entry)
        except Exception:
            _logger.exception("retrain_orchestrator_log_write_failed")
        await self._send_failure_email(exc, now=now)
        return entry

    async def _count_human_labels(self, now: datetime) -> int:
        cutoff = now - timedelta(days=self._settings.threshold_tuner_lookback_days)
        cutoff_iso = cutoff.isoformat()
        hot = await self._store.read_recent(limit=_LOOKBACK_MERGE_HOT)
        cold, _ = await self._archive.query(
            date_from=cutoff_iso,
            limit=_LOOKBACK_MERGE_COLD,
        )
        seen: set[str] = set()
        count = 0
        for source in (hot, cold):
            for alert in source:
                sid = str(alert.id)
                if sid in seen:
                    continue
                if alert.timestamp < cutoff:
                    continue
                seen.add(sid)
                if alert.label is not None:
                    count += 1
        return count

    async def _send_failure_email(self, exc: Exception, *, now: datetime) -> None:
        try:
            description = (
                f"Weekly retrain failed: {type(exc).__name__}: {exc!s}"[:500]
            )
            alert = Alert(
                timestamp=now,
                type="log",
                service="retrain-job",
                score=0.99,
                severity="HIGH",
                description=description,
            )
            await self._email_alerter.send(alert)
        except Exception:
            _logger.exception("retrain_failure_email_send_failed")


# ── Standalone CLI entry ─────────────────────────────────────────────────


async def _build_orchestrator() -> tuple[RetrainOrchestrator, RedisClient]:
    """Construct an orchestrator with all dependencies from Settings."""
    settings = get_settings()
    redis = RedisClient(
        settings.redis_url,
        max_connections=settings.redis_max_connections,
        timeout_sec=settings.redis_timeout_sec,
    )
    await redis.connect()

    vocab = Vocab.load(settings.model_dir / "vocab.json")
    parser = Drain3Parser(settings.model_dir / "drain3_state.bin", vocab)

    version_store = ModelVersionStore(settings.model_dir)
    fallback = StatisticalFallback()
    predictor = Predictor(version_store, fallback, device=settings.device)
    await predictor.load()

    archive = SqliteArchive(settings.alert_db_path)
    store = AlertStore(redis, archive)
    cooldown = AlertCooldown(redis, cooldown_sec=settings.alert_cooldown_sec)
    email_alerter = EmailAlerter(settings, cooldown)
    log_writer = RetrainLogWriter(settings.history_dir / "retrain_log.json")

    orchestrator = RetrainOrchestrator(
        predictor=predictor,
        redis=redis,
        store=store,
        archive=archive,
        version_store=version_store,
        vocab=vocab,
        parser=parser,
        email_alerter=email_alerter,
        log_writer=log_writer,
        settings=settings,
    )
    return orchestrator, redis


async def _main() -> int:
    orchestrator, redis = await _build_orchestrator()
    try:
        entry = await orchestrator.run()
        sys.stdout.write(entry.model_dump_json(indent=2))
        sys.stdout.write("\n")
        return 0 if entry.outcome != RetrainOutcome.FAILED else 1
    finally:
        await redis.close()


__all__ = ["RetrainOrchestrator"]


if __name__ == "__main__":  # pragma: no cover  (CLI entry)
    raise SystemExit(asyncio.run(_main()))
