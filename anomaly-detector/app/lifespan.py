"""FastAPI lifespan: bring up shared resources at startup, tear them down at shutdown.

Resources managed here:
    - RedisClient (single shared pool)
    - LogRouter background task

The lifespan probes Redis with PING at startup and fails loudly if unreachable —
the app refuses to serve traffic without its dependencies.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from time import monotonic
from typing import TYPE_CHECKING

from anomaly_shared.models.hybrid_model import (
    FUNNEL_HIDDEN_DIM,
    FUNNEL_LSTM_LAYERS,
    funnel_n_heads,
)
from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.feature_engine import FEAT_DIM as LOG_FEAT_DIM
from anomaly_shared.parser.vocab import Vocab

from app.alerting.dedup import AlertCooldown
from app.alerting.email_alerting import EmailAlerter
from app.alerting.subscriber import EmailSubscriber
from app.config import get_settings
from app.detection.correlator import Correlator
from app.detection.funnel_detector import FunnelDetector
from app.detection.log_detector import LogDetector
from app.detection.statistical_fallback import StatisticalFallback
from app.detection.threshold import DynamicThreshold
from app.models.predictor import Predictor
from app.models.versioning import ModelVersionStore
from app.parser.log_router import LogRouter
from app.scheduler.retention import RetentionJob
from app.scheduler.retrain_job import RetrainOrchestrator
from app.scheduler.retrain_log import RetrainLogWriter
from app.scheduler.scheduler import RetrainScheduler
from app.storage.alert_store import AlertStore
from app.storage.baseline_redis import RedisBaselineStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    import asyncio as _asyncio
    from collections.abc import AsyncIterator

    from fastapi import FastAPI

    from app.detection.alert import Alert

_logger = logging.getLogger(__name__)

# How long we wait for background tasks to shut down cleanly before giving up
# and proceeding with process exit.
_SHUTDOWN_TIMEOUT_SEC: float = 5.0

# Extra feature columns the funnel aggregator appends after the per-event
# counts: conversion_rate + error_rate. The model's input_dim therefore is
# ``len(funnel_events) + FUNNEL_EXTRA_FEATURES``. Kept in sync with
# ``anomaly_base_model_trainer.src.funnel_trainer._build_funnel_vectors``.
FUNNEL_EXTRA_FEATURES: int = 2


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:  # noqa: PLR0915
    """Startup → yield → shutdown for the FastAPI app."""
    settings = get_settings()
    app.state.started_at = monotonic()
    app.state.settings = settings

    # ── Startup ──────────────────────────────────────────────────────────
    _logger.info(
        "app_startup_begin",
        extra={"env": settings.env, "version": settings.app_version},
    )

    redis = RedisClient(
        settings.redis_url,
        max_connections=settings.redis_max_connections,
        timeout_sec=settings.redis_timeout_sec,
    )
    try:
        await redis.connect()
    except Exception:
        _logger.exception("app_startup_redis_unreachable")
        # Closing the partially-constructed pool keeps file descriptors clean.
        await redis.close()
        raise
    app.state.redis = redis

    # ── Vocab + Drain3 parser + baseline store ──────────────────────────
    vocab_path = settings.model_dir / "vocab.json"
    vocab = Vocab.load(vocab_path)
    drain3_state = settings.model_dir / "drain3_state.bin"
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    parser = Drain3Parser(drain3_state, vocab)
    app.state.vocab = vocab
    app.state.parser = parser
    app.state.baseline_store = RedisBaselineStore(redis)
    _logger.info(
        "app_startup_parser_ready",
        extra={"templates": vocab.template_count, "services": vocab.service_count},
    )

    log_router = LogRouter(
        redis=redis,
        funnel_events=settings.funnel_events,
        start_id="$",
        parser=parser,
    )
    app.state.log_router = log_router

    # ── Model + detectors + correlator ──────────────────────────────────
    # Two independent ModelVersionStores so the log and funnel models can
    # be versioned + rolled back independently. ``ModelVersionStore`` with
    # kind="log" still honors the legacy ``latest.txt`` pointer so deploys
    # that predate this split keep working.
    log_version_store = ModelVersionStore(settings.model_dir, kind="log")
    funnel_version_store = ModelVersionStore(settings.model_dir, kind="funnel")
    fallback = StatisticalFallback()

    # Log model: FEAT_DIM (5) input — message-template + level + service +
    # time-delta + error-rate (see anomaly_shared.parser.feature_engine).
    log_predictor = Predictor(
        log_version_store,
        fallback,
        device=settings.device,
        input_dim=LOG_FEAT_DIM,
    )
    await log_predictor.load()

    # Funnel model: len(funnel_events) + 2 input — one count per funnel step
    # plus conversion_rate + error_rate (see funnel_trainer._build_funnel_vectors).
    # Pass the funnel-specific hyperparameters so the architecture matches
    # the trainer's smaller-capacity funnel model (otherwise state_dict
    # load fails and the predictor silently degrades to StatisticalFallback).
    funnel_input_dim = len(settings.funnel_events) + FUNNEL_EXTRA_FEATURES
    funnel_predictor = Predictor(
        funnel_version_store,
        fallback,
        device=settings.device,
        input_dim=funnel_input_dim,
        model_kwargs={
            "hidden_dim": FUNNEL_HIDDEN_DIM,
            "lstm_layers": FUNNEL_LSTM_LAYERS,
            "n_heads": funnel_n_heads(funnel_input_dim),
        },
    )
    await funnel_predictor.load()

    # Predictor / store aliases for backward-compat with API consumers
    # (dashboard /model/versions + retrain orchestrator) that pre-date the
    # split. They point at the log artefacts — the historical default.
    app.state.predictor = log_predictor
    app.state.version_store = log_version_store
    app.state.log_predictor = log_predictor
    app.state.funnel_predictor = funnel_predictor
    app.state.log_version_store = log_version_store
    app.state.funnel_version_store = funnel_version_store

    archive = SqliteArchive(settings.alert_db_path)
    alert_store = AlertStore(redis, archive)
    app.state.alert_store = alert_store
    app.state.alert_archive = archive

    log_threshold = DynamicThreshold(
        redis,
        stream="log",
        window_days=settings.dynamic_threshold_window_days,
        default=settings.anomaly_threshold,
    )
    funnel_threshold = DynamicThreshold(
        redis,
        stream="funnel",
        window_days=settings.dynamic_threshold_window_days,
        default=settings.anomaly_threshold,
    )
    app.state.log_threshold = log_threshold
    app.state.funnel_threshold = funnel_threshold

    detector_queue: _asyncio.Queue[Alert] = asyncio.Queue(maxsize=10_000)
    correlated_queue: _asyncio.Queue[Alert] = asyncio.Queue(maxsize=10_000)
    app.state.alert_queue_raw = detector_queue
    app.state.alert_queue_out = correlated_queue

    log_detector = LogDetector(
        redis=redis,
        predictor=log_predictor,
        alert_store=alert_store,
        threshold=log_threshold,
        vocab=vocab,
        alert_queue=detector_queue,
        window_size=settings.log_window_size,
    )
    funnel_detector = FunnelDetector(
        redis=redis,
        predictor=funnel_predictor,
        alert_store=alert_store,
        threshold=funnel_threshold,
        baseline=app.state.baseline_store,
        funnel_events=list(settings.funnel_events),
        alert_queue=detector_queue,
        tick_seconds=settings.funnel_bucket_sec,
    )
    correlator = Correlator(
        alert_store=alert_store,
        in_queue=detector_queue,
        out_queue=correlated_queue,
    )
    app.state.log_detector = log_detector
    app.state.funnel_detector = funnel_detector
    app.state.correlator = correlator

    # ── Email pipeline ──────────────────────────────────────────────────
    cooldown = AlertCooldown(redis, cooldown_sec=settings.alert_cooldown_sec)
    email_alerter = EmailAlerter(settings, cooldown)
    email_subscriber = EmailSubscriber(alerter=email_alerter, in_queue=correlated_queue)
    app.state.email_alerter = email_alerter
    app.state.email_subscriber = email_subscriber

    # ── Weekly retrain + nightly retention orchestrators + APScheduler ──
    retrain_log_writer = RetrainLogWriter(settings.history_dir / "retrain_log.json")
    retrain_orchestrator = RetrainOrchestrator(
        predictor=log_predictor,
        redis=redis,
        store=alert_store,
        archive=archive,
        version_store=log_version_store,
        vocab=vocab,
        parser=parser,
        email_alerter=email_alerter,
        log_writer=retrain_log_writer,
        settings=settings,
    )
    retention_job = RetentionJob(redis, alert_store, archive, settings)
    retrain_scheduler = RetrainScheduler(
        retrain_orchestrator,
        settings.retrain_schedule,
        retention=retention_job,
        retention_cron_expr=settings.retention_schedule,
    )
    retrain_scheduler.start()
    app.state.retrain_orchestrator = retrain_orchestrator
    app.state.retention_job = retention_job
    app.state.retrain_scheduler = retrain_scheduler

    app.state.background_tasks = [
        asyncio.create_task(log_router.run(), name="log-router"),
        asyncio.create_task(log_detector.run(), name="log-detector"),
        asyncio.create_task(funnel_detector.run(), name="funnel-detector"),
        asyncio.create_task(correlator.run(), name="correlator"),
        asyncio.create_task(email_subscriber.run(), name="email-subscriber"),
    ]

    _logger.info("app_startup_complete")

    # Expose the (log) model version on /health.
    app.state.model_version = log_predictor.version

    try:
        yield
    finally:
        # ── Shutdown ─────────────────────────────────────────────────────
        _logger.info("app_shutdown_begin")
        await retrain_scheduler.stop()
        await log_router.stop()
        await log_detector.stop()
        await funnel_detector.stop()
        await correlator.stop()
        await email_subscriber.stop()
        for task in app.state.background_tasks:
            task.cancel()

        # Wait for cancellation to settle.
        if app.state.background_tasks:
            await asyncio.wait(
                app.state.background_tasks,
                timeout=_SHUTDOWN_TIMEOUT_SEC,
            )

        # Persist parser + vocab on shutdown so we don't lose progress.
        try:
            parser.save()
            vocab.save(vocab_path)
        except Exception:
            _logger.exception("app_shutdown_parser_save_failed")

        try:
            await asyncio.wait_for(redis.close(), timeout=_SHUTDOWN_TIMEOUT_SEC)
        except TimeoutError:
            _logger.warning("app_shutdown_redis_close_timed_out")
        _logger.info("app_shutdown_complete")


__all__ = ["lifespan"]
