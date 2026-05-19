"""Feature engineering: sliding-window log tensors + funnel-event bucket aggregation.

Two stateful builders consumed by the trainer and the detector:

* ``LogSequenceBuilder`` keeps a per-instance ``collections.deque`` of the
  last N log events and exposes ``build()`` to materialize them as a
  ``[window_size, FEAT_DIM]`` float32 tensor.
* ``FunnelBucketAggregator`` aggregates funnel events into one-minute
  buckets and z-scores them against a 4-week seasonality baseline
  (sourced via a small ``BaselineStore`` protocol).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter, deque
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import torch

if TYPE_CHECKING:
    from anomaly_shared.parser.vocab import Vocab
    from anomaly_shared.schemas.log_event import LogEvent

_logger = logging.getLogger(__name__)

# Numeric stability epsilon for z-score denominators.
_EPS: float = 1e-6
# Feature dimension produced per row of LogSequenceBuilder.build().
FEAT_DIM: int = 5

# Mapping from LogEvent.level → integer id.
LEVEL_IDS: dict[str, int] = {
    "DEBUG": 0,
    "INFO": 1,
    "WARN": 2,
    "ERROR": 3,
    "CRITICAL": 4,
}
_UNKNOWN_LEVEL_ID: int = 1  # treat unknown as INFO


class SequenceNotReadyError(RuntimeError):
    """Raised by ``LogSequenceBuilder.build()`` when the window is not yet full."""


class LogSequenceBuilder:
    """Sliding-window log feature tensor builder.

    Features per row (float32):
        0: template_id
        1: level_id
        2: service_id
        3: time_delta_sec   (seconds since previous event in the window)
        4: error_rate       (fraction of window that is ERROR/CRITICAL so far)
    """

    def __init__(self, window_size: int, vocab: Vocab) -> None:
        """Construct an empty builder of the given window size."""
        if window_size < 2:  # noqa: PLR2004
            msg = "window_size must be >= 2"
            raise ValueError(msg)
        self._window_size = window_size
        self._vocab = vocab
        self._buffer: deque[tuple[int, int, int, float, str]] = deque(maxlen=window_size)
        self._prev_ts: datetime | None = None
        self._error_count: int = 0
        self._total_count: int = 0

    @property
    def window_size(self) -> int:
        """Configured window size (kept stable for the builder's lifetime)."""
        return self._window_size

    def add(self, event: LogEvent, template_id: int) -> None:
        """Append a new event to the window."""
        level_id = LEVEL_IDS.get(event.level, _UNKNOWN_LEVEL_ID)
        service_id = self._vocab.add_service(event.service)
        delta: float = 0.0
        if self._prev_ts is not None:
            raw = (event.timestamp - self._prev_ts).total_seconds()
            delta = raw if math.isfinite(raw) and raw >= 0 else 0.0
        self._prev_ts = event.timestamp

        # When the deque is full and an old element is about to be evicted,
        # update running counts so error_rate stays accurate.
        if len(self._buffer) == self._window_size:
            _, evicted_level, _, _, evicted_level_name = self._buffer[0]
            del evicted_level  # unused, kept for clarity
            if evicted_level_name in {"ERROR", "CRITICAL"}:
                self._error_count -= 1
            self._total_count -= 1

        if event.level in {"ERROR", "CRITICAL"}:
            self._error_count += 1
        self._total_count += 1

        self._buffer.append((template_id, level_id, service_id, delta, event.level))

    def ready(self) -> bool:
        """True when the window is full and ``build()`` will succeed."""
        return len(self._buffer) == self._window_size

    def build(self) -> torch.Tensor:
        """Materialize the buffered events into a ``[window_size, FEAT_DIM]`` tensor."""
        if not self.ready():
            msg = (
                f"sequence not ready: have {len(self._buffer)} events, "
                f"need {self._window_size}"
            )
            raise SequenceNotReadyError(msg)
        error_rate = self._error_count / self._total_count if self._total_count else 0.0
        rows = np.empty((self._window_size, FEAT_DIM), dtype=np.float32)
        for i, (template_id, level_id, service_id, delta, _level_name) in enumerate(self._buffer):
            rows[i, 0] = float(template_id)
            rows[i, 1] = float(level_id)
            rows[i, 2] = float(service_id)
            rows[i, 3] = float(delta)
            rows[i, 4] = float(error_rate)
        # NaN safety: defensive — numpy.float32 conversion can produce nan
        # from infinities or oversized deltas; clamp those to zero.
        if not np.isfinite(rows).all():
            rows = np.nan_to_num(rows, nan=0.0, posinf=1e6, neginf=-1e6)
        return torch.from_numpy(rows)

    def reset(self) -> None:
        """Clear the buffer (used between unrelated services in tests/CLIs)."""
        self._buffer.clear()
        self._prev_ts = None
        self._error_count = 0
        self._total_count = 0


# ─── Funnel aggregation ──────────────────────────────────────────────────────


@runtime_checkable
class BaselineStore(Protocol):
    """Source of (mean, std) for a given (weekday, hour, event_name) bucket.

    Implementations: ``RedisBaselineStore`` (detector) and an in-memory variant
    used by the trainer when computing seasonality from raw data.
    """

    async def get(self, weekday: int, hour: int, event: str) -> tuple[float, float]:
        """Return ``(mean, std)`` for the bucket, or ``(0.0, 0.0)`` if unseen."""


class FunnelBucketAggregator:
    """1-minute funnel-event aggregator producing a z-scored feature vector.

    Returned vector layout (length = ``len(funnel_events) + 2``):
        - one slot per funnel event in declared order (z-score against baseline)
        - conversion_rate: purchase / page_view (0 when page_view==0)
        - error_rate: provided externally via ``set_error_rate``
    """

    def __init__(self, funnel_events: list[str], baseline: BaselineStore) -> None:
        """Construct the aggregator for the given ordered event list."""
        if not funnel_events:
            msg = "funnel_events must not be empty"
            raise ValueError(msg)
        self._events: list[str] = list(funnel_events)
        self._event_index: dict[str, int] = {e: i for i, e in enumerate(self._events)}
        self._baseline = baseline
        self._counts: Counter[tuple[datetime, str]] = Counter()
        self._error_rates: dict[datetime, float] = {}
        self._lock = asyncio.Lock()

    @property
    def vector_dim(self) -> int:
        """Length of vectors returned by ``build()``."""
        return len(self._events) + 2

    @staticmethod
    def _bucket_key(ts: datetime) -> datetime:
        """Floor ``ts`` to the minute (UTC). Used as the per-bucket key."""
        return ts.replace(second=0, microsecond=0)

    async def add_event(self, timestamp: datetime, event_name: str) -> None:
        """Bucket an event by its minute. Unknown event_names are dropped."""
        if event_name not in self._event_index:
            return
        async with self._lock:
            self._counts[(self._bucket_key(timestamp), event_name)] += 1

    async def set_error_rate(self, timestamp: datetime, error_rate: float) -> None:
        """Set the system error_rate for the bucket containing ``timestamp``."""
        bucket = self._bucket_key(timestamp)
        async with self._lock:
            self._error_rates[bucket] = max(0.0, min(1.0, float(error_rate)))

    async def build(self, now: datetime) -> tuple[torch.Tensor, dict[str, float]]:
        """Z-score the bucket containing ``now`` against baseline.

        Returns:
            (vector, raw_counts_dict). ``raw_counts_dict`` contains the integer
            counts per event in the bucket plus ``conversion_rate`` and
            ``error_rate`` so callers (alert renderers) can show real numbers.
        """
        bucket = self._bucket_key(now)
        async with self._lock:
            counts_for_bucket = {
                event: self._counts.get((bucket, event), 0) for event in self._events
            }
            err_rate = self._error_rates.get(bucket, 0.0)

        z_values: list[float] = []
        for event in self._events:
            count = counts_for_bucket[event]
            mean, std = await self._baseline.get(bucket.weekday(), bucket.hour, event)
            denom = max(std, _EPS)
            z = (count - mean) / denom if std > 0 else 0.0
            # Clamp absurd z-scores to a sane range to keep the model stable.
            z_values.append(float(np.clip(z, -10.0, 10.0)))

        page_views = counts_for_bucket.get("page_view", 0)
        purchases = counts_for_bucket.get("purchase", 0)
        conversion_rate = purchases / page_views if page_views > 0 else 0.0

        vector = torch.tensor(
            [*z_values, float(conversion_rate), float(err_rate)],
            dtype=torch.float32,
        )
        raw = {**{k: float(v) for k, v in counts_for_bucket.items()}}
        raw["conversion_rate"] = float(conversion_rate)
        raw["error_rate"] = float(err_rate)
        return vector, raw

    def prune_older_than(self, cutoff: datetime) -> int:
        """Drop bucket state with key < ``cutoff``. Returns count removed."""
        cutoff_key = self._bucket_key(cutoff)
        to_remove_counts: list[tuple[datetime, str]] = [
            k for k in self._counts if k[0] < cutoff_key
        ]
        for key in to_remove_counts:
            del self._counts[key]
        to_remove_errors: list[datetime] = [
            k for k in self._error_rates if k < cutoff_key
        ]
        for ekey in to_remove_errors:
            del self._error_rates[ekey]
        return len(to_remove_counts) + len(to_remove_errors)


def compute_seasonality_baseline(
    events: list[tuple[datetime, str]],
    funnel_events: list[str],
) -> dict[tuple[int, int, str], tuple[float, float]]:
    """Compute (mean, std) per (weekday, hour, event) from a stream of events.

    Aggregates per-minute counts, then groups buckets by (weekday, hour, event)
    to produce a sample mean and sample std. Used by the trainer to seed the
    detector's Redis baseline store.
    """
    allowed = set(funnel_events)
    per_minute: dict[tuple[datetime, str], int] = {}
    for ts, ev in events:
        if ev not in allowed:
            continue
        bucket = ts.replace(second=0, microsecond=0)
        per_minute[(bucket, ev)] = per_minute.get((bucket, ev), 0) + 1

    grouped: dict[tuple[int, int, str], list[int]] = {}
    for (bucket, ev), count in per_minute.items():
        key = (bucket.weekday(), bucket.hour, ev)
        grouped.setdefault(key, []).append(count)

    out: dict[tuple[int, int, str], tuple[float, float]] = {}
    for key, samples in grouped.items():
        arr = np.asarray(samples, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0  # noqa: PLR2004
        out[key] = (mean, std)
    return out


__all__ = [
    "FEAT_DIM",
    "LEVEL_IDS",
    "BaselineStore",
    "FunnelBucketAggregator",
    "LogSequenceBuilder",
    "SequenceNotReadyError",
    "compute_seasonality_baseline",
]


# Backwards-compatible alias matching one-day-old tests/imports.
_ = timedelta  # keep timedelta importable if downstream wants it (no public re-export)
