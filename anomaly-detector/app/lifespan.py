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

from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.vocab import Vocab

from app.config import get_settings
from app.parser.log_router import LogRouter
from app.storage.baseline_redis import RedisBaselineStore
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi import FastAPI

_logger = logging.getLogger(__name__)

# How long we wait for background tasks to shut down cleanly before giving up
# and proceeding with process exit.
_SHUTDOWN_TIMEOUT_SEC: float = 5.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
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

    app.state.background_tasks = [asyncio.create_task(log_router.run(), name="log-router")]

    _logger.info("app_startup_complete")

    try:
        yield
    finally:
        # ── Shutdown ─────────────────────────────────────────────────────
        _logger.info("app_shutdown_begin")
        await log_router.stop()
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
