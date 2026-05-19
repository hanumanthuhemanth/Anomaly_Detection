"""GET /dashboard/alerts — paginated, filterable list merging hot + cold tiers.

Read path:
    1. Pull up to ``dashboard_list_hot_max`` most-recent alerts from Redis.
    2. Apply filters (severity/type/label/service/date) in Python.
    3. Pull matching alerts from the SQLite archive (already filtered in SQL).
    4. Deduplicate by id (hot tier wins — newest writes live there briefly
       before the nightly retention job moves them to SQLite).
    5. Sort merged set by timestamp DESC.
    6. Slice for the requested page.

In steady state hot and cold are disjoint (T8.5 nightly migration), so the
overlap branch rarely fires; it is kept for the migration-window edge case.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import get_settings
from app.detection.alert import Alert
from app.security.jwt import get_current_user

if TYPE_CHECKING:
    from app.storage.alert_store import AlertStore
    from app.storage.sqlite_archive import SqliteArchive

_logger = logging.getLogger(__name__)


AlertTypeQ = Literal["log", "funnel", "correlated"]
SeverityQ = Literal["HIGH", "MEDIUM", "LOW"]
StatusQ = Literal["real", "false", "ignore"]


class AlertFilters(BaseModel):
    """Query parameters for the alerts listing endpoint."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)
    service: str | None = Field(default=None, max_length=64)
    severity: SeverityQ | None = None
    type: AlertTypeQ | None = None
    status: StatusQ | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None

    @model_validator(mode="after")
    def _date_range_valid(self) -> Self:
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            msg = "date_from must be <= date_to"
            raise ValueError(msg)
        return self


class AlertListResponse(BaseModel):
    """Envelope for the alerts listing."""

    items: list[Alert]
    total: int
    page: int
    limit: int


router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _matches(alert: Alert, filters: AlertFilters) -> bool:
    if filters.service is not None and alert.service != filters.service:
        return False
    if filters.severity is not None and alert.severity != filters.severity:
        return False
    if filters.type is not None and alert.type != filters.type:
        return False
    if filters.status is not None and alert.label != filters.status:
        return False
    if filters.date_from is not None and alert.timestamp < filters.date_from:
        return False
    return not (filters.date_to is not None and alert.timestamp > filters.date_to)


async def _list_merged(
    store: AlertStore,
    archive: SqliteArchive,
    filters: AlertFilters,
    *,
    hot_max: int,
    cold_max: int,
) -> tuple[list[Alert], int]:
    hot_recent = await store.read_recent(limit=hot_max, offset=0)
    hot_filtered = [a for a in hot_recent if _matches(a, filters)]

    cold_items, cold_total = await archive.query(
        service=filters.service,
        severity=filters.severity,
        alert_type=filters.type,
        label=filters.status,
        date_from=filters.date_from.isoformat() if filters.date_from else None,
        date_to=filters.date_to.isoformat() if filters.date_to else None,
        limit=cold_max,
        offset=0,
    )

    hot_ids: set[UUID] = {a.id for a in hot_filtered}
    cold_only = [a for a in cold_items if a.id not in hot_ids]
    overlap = len(cold_items) - len(cold_only)

    merged = [*hot_filtered, *cold_only]
    merged.sort(key=lambda a: a.timestamp, reverse=True)

    if cold_total > cold_max:
        # We truncated the cold tier; total is approximated from sqlite's count.
        _logger.warning(
            "dashboard_list_cold_truncated",
            extra={"cold_total": cold_total, "cold_max": cold_max},
        )
        total = len(hot_filtered) + cold_total - overlap
    else:
        total = len(merged)

    offset = (filters.page - 1) * filters.limit
    page_items = merged[offset : offset + filters.limit]
    return page_items, total


@router.get(
    "/alerts",
    response_model=AlertListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_alerts(
    request: Request,
    filters: Annotated[AlertFilters, Query()],
    _user: Annotated[str, Depends(get_current_user)],
) -> AlertListResponse:
    """Return a paginated, filtered list of alerts from both tiers."""
    settings = get_settings()
    store: AlertStore = request.app.state.alert_store
    archive: SqliteArchive = request.app.state.alert_archive
    items, total = await _list_merged(
        store,
        archive,
        filters,
        hot_max=settings.dashboard_list_hot_max,
        cold_max=settings.dashboard_list_cold_max,
    )
    return AlertListResponse(
        items=items,
        total=total,
        page=filters.page,
        limit=filters.limit,
    )


__all__ = ["AlertFilters", "AlertListResponse", "router"]
