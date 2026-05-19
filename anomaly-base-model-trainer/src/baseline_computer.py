"""In-memory baseline computer + BaselineStore for the funnel trainer.

Thin wrappers around ``anomaly_shared.parser.feature_engine.compute_seasonality_baseline``
so the funnel trainer can z-score events against the same statistics it is
computing — without round-tripping through Redis during training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from anomaly_shared.parser.feature_engine import (
    BaselineStore,
    compute_seasonality_baseline,
)

if TYPE_CHECKING:
    from datetime import datetime


class InMemoryBaselineStore(BaselineStore):
    """In-process ``BaselineStore`` backed by a frozen dict.

    Used by the trainer to provide z-scores during model training, and to
    export the seasonality dict that the detector seeds into Redis.
    """

    def __init__(
        self,
        seasonality: dict[tuple[int, int, str], tuple[float, float]],
    ) -> None:
        """Wrap a pre-computed seasonality mapping."""
        self._table = dict(seasonality)

    @classmethod
    def from_events(
        cls,
        events: list[tuple[datetime, str]],
        funnel_events: list[str],
    ) -> InMemoryBaselineStore:
        """Compute the seasonality from an event stream and return a populated store."""
        table = compute_seasonality_baseline(events, funnel_events)
        return cls(table)

    async def get(self, weekday: int, hour: int, event: str) -> tuple[float, float]:
        """Return ``(mean, std)`` for the bucket or ``(0.0, 0.0)`` if missing."""
        return self._table.get((weekday, hour, event), (0.0, 0.0))

    def export_for_seeding(self) -> dict[tuple[int, int, str], tuple[float, float]]:
        """Return a copy of the seasonality dict suitable for Redis seeding."""
        return dict(self._table)

    @property
    def buckets(self) -> int:
        """How many (weekday, hour, event) tuples are populated."""
        return len(self._table)


__all__ = ["InMemoryBaselineStore"]
