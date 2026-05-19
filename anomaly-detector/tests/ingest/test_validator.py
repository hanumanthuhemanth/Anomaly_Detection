"""Tests for the IngestRequest body validator."""

from __future__ import annotations

import pytest
from anomaly_shared.schemas.log_event import LogEvent
from pydantic import ValidationError

from app.ingest.validator import MAX_BATCH_SIZE, IngestRequest


def _event(service: str = "svc") -> LogEvent:
    return LogEvent(
        timestamp="2024-01-15T10:00:00Z",
        level="INFO",
        service=service,
        message="ok",
    )


def test_single_event_normalizes_to_one_element_list() -> None:
    req = IngestRequest.model_validate(_event().model_dump(mode="json"))
    items = req.normalize()
    assert len(items) == 1
    assert items[0].service == "svc"


def test_batch_of_one_accepted() -> None:
    req = IngestRequest.model_validate([_event().model_dump(mode="json")])
    assert len(req.normalize()) == 1


def test_batch_at_max_accepted() -> None:
    payload = [_event().model_dump(mode="json") for _ in range(MAX_BATCH_SIZE)]
    req = IngestRequest.model_validate(payload)
    assert len(req.normalize()) == MAX_BATCH_SIZE


def test_batch_over_max_rejected() -> None:
    payload = [_event().model_dump(mode="json") for _ in range(MAX_BATCH_SIZE + 1)]
    with pytest.raises(ValidationError, match="exceeds maximum"):
        IngestRequest.model_validate(payload)


def test_empty_batch_rejected() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        IngestRequest.model_validate([])
