"""Request body validation for POST /ingest.

Accepts either a single ``LogEvent`` or a list of up to ``MAX_BATCH_SIZE``
events. Larger payloads are rejected with HTTP 422.
"""

from __future__ import annotations

from anomaly_shared.schemas.log_event import LogEvent
from pydantic import RootModel, field_validator

MAX_BATCH_SIZE: int = 1000


class IngestRequest(RootModel[LogEvent | list[LogEvent]]):
    """Wrapper accepting one LogEvent or a list of LogEvents."""

    @field_validator("root")
    @classmethod
    def _enforce_batch_size(cls, value: LogEvent | list[LogEvent]) -> LogEvent | list[LogEvent]:
        """Reject empty batches and batches larger than ``MAX_BATCH_SIZE``."""
        if isinstance(value, list):
            if not value:
                msg = "batch must contain at least one event"
                raise ValueError(msg)
            if len(value) > MAX_BATCH_SIZE:
                msg = f"batch size {len(value)} exceeds maximum of {MAX_BATCH_SIZE}"
                raise ValueError(msg)
        return value

    def normalize(self) -> list[LogEvent]:
        """Always return a list — single events get wrapped in a one-element list."""
        if isinstance(self.root, list):
            return self.root
        return [self.root]


__all__ = ["MAX_BATCH_SIZE", "IngestRequest"]
