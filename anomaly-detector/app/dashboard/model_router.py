"""GET /dashboard/model/versions + POST /dashboard/model/rollback.

The rollback flow:
    1. Validate `confirm: true` (guards against accidental UI clicks).
    2. ``ModelVersionStore.rollback`` flips ``latest.txt`` to the target;
       raises ValueError when the target file is missing → 400.
    3. ``Predictor.load`` reads ``latest.txt`` and hot-swaps the in-memory
       model. ``load`` never raises — on read failure it sets
       ``predictor.version = 'fallback'``, which we detect after the call
       and treat as a hot-swap failure: revert ``latest.txt`` to the
       previously-loaded version, reload, and return 500.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated, ClassVar

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from app.models.predictor import FALLBACK_VERSION
from app.security.jwt import get_current_user

if TYPE_CHECKING:
    from app.models.predictor import Predictor
    from app.models.versioning import ModelVersionStore

_logger = logging.getLogger(__name__)


class ModelVersionInfoResponse(BaseModel):
    """Single model version as surfaced to the dashboard."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str
    path: str
    size_bytes: int
    mtime: str
    is_current: bool


class RollbackRequest(BaseModel):
    """Roll the in-memory model back to a previously-saved version."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    version: str = Field(min_length=1, max_length=256)
    confirm: bool


class RollbackResponse(BaseModel):
    """Response from a successful rollback."""

    version: str


router = APIRouter(prefix="/dashboard/model", tags=["dashboard"])


@router.get(
    "/versions",
    response_model=list[ModelVersionInfoResponse],
    status_code=status.HTTP_200_OK,
)
async def list_versions(
    request: Request,
    _user: Annotated[str, Depends(get_current_user)],
) -> list[ModelVersionInfoResponse]:
    """List all available model versions newest-first; flag the current one."""
    version_store: ModelVersionStore = request.app.state.version_store
    current = version_store.current_version()
    return [
        ModelVersionInfoResponse(
            name=info.name,
            path=str(info.path),
            size_bytes=info.size_bytes,
            mtime=info.mtime.isoformat(),
            is_current=info.name == current,
        )
        for info in version_store.list_versions()
    ]


@router.post(
    "/rollback",
    response_model=RollbackResponse,
    status_code=status.HTTP_200_OK,
)
async def rollback_model(
    request: Request,
    body: RollbackRequest,
    _user: Annotated[str, Depends(get_current_user)],
) -> RollbackResponse:
    """Repoint latest.txt + hot-swap the predictor. Reverts on hot-swap failure."""
    if not body.confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="confirm: true required for rollback",
        )

    version_store: ModelVersionStore = request.app.state.version_store
    predictor: Predictor = request.app.state.predictor

    previous = version_store.current_version()

    try:
        await version_store.rollback(body.version)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    await predictor.load()
    if predictor.version != body.version:
        # Load fell back to ``fallback`` — the file failed to deserialize or
        # didn't match the architecture. Revert latest.txt + restore previous
        # in-memory model. Recovery errors are logged but the original failure
        # is still surfaced as 500.
        _logger.error(
            "rollback_load_failed_reverting",
            extra={
                "requested": body.version,
                "actual_version": predictor.version,
                "previous": previous,
            },
        )
        if previous is not None and previous != FALLBACK_VERSION:
            try:
                await version_store.rollback(previous)
                await predictor.load()
            except ValueError:
                _logger.exception("rollback_recovery_failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="hot-swap failed; reverted",
        )

    _logger.info(
        "model_rollback_succeeded",
        extra={"version": predictor.version, "previous": previous},
    )
    return RollbackResponse(version=predictor.version)


__all__ = [
    "ModelVersionInfoResponse",
    "RollbackRequest",
    "RollbackResponse",
    "router",
]
