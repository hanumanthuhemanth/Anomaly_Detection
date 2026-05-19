"""GET /dashboard/stats and GET /dashboard/scores/live (SSE).

Stats: counts (today / real / false), false-alarm rate, model version,
last retrain timestamp.

Scores SSE: yields a JSON-encoded data event every
``dashboard_sse_data_sec``; sends a comment heartbeat every
``dashboard_sse_heartbeat_sec`` when no data event is due. Client
disconnects propagate as :class:`asyncio.CancelledError` which we log
and re-raise.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, ClassVar

import orjson
from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict
from redis.exceptions import RedisError

from app.config import get_settings
from app.security.jwt import get_current_user

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from app.detection.threshold import DynamicThreshold
    from app.models.predictor import Predictor
    from app.models.versioning import ModelVersionStore
    from app.storage.alert_store import AlertStore
    from app.storage.sqlite_archive import SqliteArchive

_logger = logging.getLogger(__name__)


class StatsResponse(BaseModel):
    """Aggregate counters surfaced to the dashboard header."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    today_total: int
    today_real: int
    today_false: int
    false_alarm_rate: float
    model_version: str
    last_retrain_ts: str | None


router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _today_start() -> datetime:
    now = datetime.now(tz=UTC)
    return datetime(now.year, now.month, now.day, tzinfo=UTC)


@router.get(
    "/stats",
    response_model=StatsResponse,
    status_code=status.HTTP_200_OK,
)
async def get_stats(
    request: Request,
    _user: Annotated[str, Depends(get_current_user)],
) -> StatsResponse:
    """Counts since UTC midnight + model + retrain timestamp."""
    settings = get_settings()
    store: AlertStore = request.app.state.alert_store
    archive: SqliteArchive = request.app.state.alert_archive
    predictor: Predictor = request.app.state.predictor
    version_store: ModelVersionStore = request.app.state.version_store

    midnight = _today_start()

    hot_recent = await store.read_recent(limit=settings.dashboard_list_hot_max)
    hot_today = [a for a in hot_recent if a.timestamp >= midnight]

    cold_items, _ = await archive.query(
        date_from=midnight.isoformat(),
        limit=settings.dashboard_list_cold_max,
    )

    hot_ids = {a.id for a in hot_today}
    cold_only = [a for a in cold_items if a.id not in hot_ids]
    today_alerts = [*hot_today, *cold_only]

    today_real = sum(1 for a in today_alerts if a.label == "real")
    today_false = sum(1 for a in today_alerts if a.label == "false")
    labelled = today_real + today_false
    false_rate = today_false / labelled if labelled > 0 else 0.0

    versions = version_store.list_versions()
    last_retrain = versions[0].mtime.isoformat() if versions else None

    return StatsResponse(
        today_total=len(today_alerts),
        today_real=today_real,
        today_false=today_false,
        false_alarm_rate=false_rate,
        model_version=predictor.version,
        last_retrain_ts=last_retrain,
    )


async def _build_data_event(
    log_threshold: DynamicThreshold,
    funnel_threshold: DynamicThreshold,
) -> bytes:
    log_score = await log_threshold.latest()
    funnel_score = await funnel_threshold.latest()
    payload = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "log_score": log_score,
        "funnel_score": funnel_score,
        "log_threshold": log_threshold.current(),
        "funnel_threshold": funnel_threshold.current(),
    }
    return b"data: " + orjson.dumps(payload) + b"\n\n"


async def _safe_data_event(
    log_threshold: DynamicThreshold,
    funnel_threshold: DynamicThreshold,
) -> bytes:
    try:
        return await _build_data_event(log_threshold, funnel_threshold)
    except (RedisError, OSError):
        _logger.exception("sse_data_event_failed")
        return b": data-error\n\n"


def _heartbeat() -> bytes:
    return b": heartbeat\n\n"


async def _sse_generator(
    log_threshold: DynamicThreshold,
    funnel_threshold: DynamicThreshold,
    *,
    heartbeat_sec: float,
    data_sec: float,
) -> AsyncIterator[bytes]:
    """Yield SSE-formatted bytes; emits a data event up-front then alternates."""
    try:
        yield await _safe_data_event(log_threshold, funnel_threshold)
        last_data = time.monotonic()
        while True:
            await asyncio.sleep(heartbeat_sec)
            now = time.monotonic()
            if now - last_data >= data_sec:
                yield await _safe_data_event(log_threshold, funnel_threshold)
                last_data = now
            else:
                yield _heartbeat()
    except asyncio.CancelledError:
        _logger.info("sse_client_disconnected")
        raise


@router.get(
    "/scores/live",
    status_code=status.HTTP_200_OK,
    response_class=StreamingResponse,
)
async def stream_scores(
    request: Request,
    _user: Annotated[str, Depends(get_current_user)],
) -> StreamingResponse:
    """Server-Sent Events stream of current log/funnel scores + thresholds."""
    settings = get_settings()
    log_threshold: DynamicThreshold = request.app.state.log_threshold
    funnel_threshold: DynamicThreshold = request.app.state.funnel_threshold

    return StreamingResponse(
        _sse_generator(
            log_threshold,
            funnel_threshold,
            heartbeat_sec=settings.dashboard_sse_heartbeat_sec,
            data_sec=settings.dashboard_sse_data_sec,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


__all__ = ["StatsResponse", "router"]
