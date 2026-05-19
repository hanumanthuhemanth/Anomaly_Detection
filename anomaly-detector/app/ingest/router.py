"""POST /ingest endpoint: validate, batch-XADD to Redis stream ``raw-logs``."""

from __future__ import annotations

import logging
import time
import uuid
from typing import TYPE_CHECKING, Annotated, Any, cast

import orjson
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from redis.exceptions import RedisError

from app.ingest.validator import IngestRequest
from app.storage.redis_client import RedisClient

if TYPE_CHECKING:
    from anomaly_shared.schemas.log_event import LogEvent

_logger = logging.getLogger(__name__)

RAW_STREAM: str = "raw-logs"
RAW_STREAM_MAXLEN: int = 500_000
LATENCY_WARN_MS: int = 100

router = APIRouter(tags=["ingest"])


def _get_redis(request: Request) -> RedisClient:
    """Return the process-wide RedisClient stored on ``app.state.redis``."""
    redis: RedisClient | None = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="redis not initialized",
        )
    return redis


def _serialize(event: LogEvent, request_id: str) -> dict[str | bytes, str | bytes]:
    """Build a Redis-friendly stream payload from a LogEvent."""
    metadata_blob = orjson.dumps(event.metadata) if event.metadata else b"{}"
    return {
        "request_id": request_id,
        "timestamp": event.timestamp.isoformat(),
        "level": event.level,
        "service": event.service,
        "message": event.message,
        "user_id": event.user_id or "",
        "session_id": event.session_id or "",
        "event_name": event.event_name or "",
        "metadata": metadata_blob,
    }


@router.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Ingest one or more log events",
)
async def ingest(
    body: IngestRequest,
    response: Response,
    redis: Annotated[RedisClient, Depends(_get_redis)],
) -> dict[str, str | int]:
    """Validate and publish events to the ``raw-logs`` Redis stream.

    Returns ``{accepted, request_id}``. A correlation ``X-Request-Id`` header
    is also set on the response.
    """
    request_id = uuid.uuid4().hex
    response.headers["X-Request-Id"] = request_id
    events = body.normalize()

    start = time.perf_counter()
    try:
        async with redis.pipeline() as pipe:
            for event in events:
                cast("Any", pipe.xadd)(
                    RAW_STREAM,
                    _serialize(event, request_id),
                    maxlen=RAW_STREAM_MAXLEN,
                    approximate=True,
                )
    except (RedisError, TimeoutError) as exc:
        _logger.exception(
            "ingest_redis_unavailable",
            extra={"request_id": request_id, "count": len(events)},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="redis unavailable",
        ) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000
    if elapsed_ms > LATENCY_WARN_MS:
        _logger.warning(
            "ingest_slow",
            extra={
                "request_id": request_id,
                "elapsed_ms": elapsed_ms,
                "count": len(events),
            },
        )

    _logger.info(
        "ingest_accepted",
        extra={
            "request_id": request_id,
            "count": len(events),
            "elapsed_ms": elapsed_ms,
        },
    )
    return {"status": "received", "accepted": len(events), "request_id": request_id}


__all__ = ["LATENCY_WARN_MS", "RAW_STREAM", "RAW_STREAM_MAXLEN", "router"]
