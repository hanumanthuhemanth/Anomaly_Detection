"""GET /health: liveness + dependency probe."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request

if TYPE_CHECKING:
    from app.storage.redis_client import RedisClient

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request) -> dict[str, str | bool | int | float | None]:
    """Return a snapshot of dependency health.

    Always returns 200 with a structured body. ``status`` is ``"ok"`` when
    every probed dependency is reachable; ``"degraded"`` when any are not.
    """
    settings = request.app.state.settings
    redis: RedisClient | None = getattr(request.app.state, "redis", None)
    started_at: float | None = getattr(request.app.state, "started_at", None)

    redis_connected = bool(await redis.ping()) if redis is not None else False
    uptime_sec = monotonic() - started_at if started_at is not None else 0.0
    overall = "ok" if redis_connected else "degraded"

    return {
        "status": overall,
        "uptime_sec": uptime_sec,
        "redis_connected": redis_connected,
        "model_version": getattr(request.app.state, "model_version", None),
        "last_alert_ts": getattr(request.app.state, "last_alert_ts", None),
        "app_version": settings.app_version,
        "env": settings.env,
    }


__all__ = ["router"]
