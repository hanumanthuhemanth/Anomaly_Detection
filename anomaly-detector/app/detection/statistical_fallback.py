"""Z-score-based anomaly scorer used when no trained model is available.

Maintains per-metric rolling statistics via Welford's online algorithm
(no O(N) memory blowup) and maps the absolute z-score to a 0..1 score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# A metric needs this many observations before its z-score is considered meaningful.
MIN_OBS: int = 10
# A z-score of 6 standard deviations is treated as the max-confidence anomaly (clamped to 1.0).
_Z_SATURATION: float = 6.0
# Cap to avoid unbounded memory growth from a buggy metric explosion.
DEFAULT_MAX_METRICS: int = 2048


@dataclass
class _WelfordState:
    """Running count, mean, M2 (sum of squared deltas)."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        """Incorporate a new observation."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        """Population variance (M2 / count). 0 when fewer than 2 observations."""
        return self.m2 / self.count if self.count >= 2 else 0.0  # noqa: PLR2004

    @property
    def stddev(self) -> float:
        """Square root of variance."""
        return math.sqrt(self.variance) if self.variance > 0 else 0.0


class StatisticalFallback:
    """Per-metric Z-score scorer with bounded memory."""

    def __init__(self, max_metrics: int = DEFAULT_MAX_METRICS) -> None:
        """Construct with a soft cap on tracked metrics."""
        self._states: dict[str, _WelfordState] = {}
        self._max_metrics = max_metrics

    def add_observation(self, metric: str, value: float) -> None:
        """Update the metric's running stats with ``value``.

        Silently drops if the metric isn't yet tracked and we've reached
        ``max_metrics`` — keeps memory bounded under buggy callers.
        """
        if not math.isfinite(value):
            return
        state = self._states.get(metric)
        if state is None:
            if len(self._states) >= self._max_metrics:
                return
            state = _WelfordState()
            self._states[metric] = state
        state.add(value)

    def score(self, metric: str, value: float) -> float:
        """Return an anomaly score in [0, 1].

        Returns 0.0 when fewer than ``MIN_OBS`` observations exist for the
        metric or when standard deviation is zero — i.e. we don't have
        enough signal yet to make a meaningful judgment.
        """
        if not math.isfinite(value):
            return 0.0
        state = self._states.get(metric)
        if state is None or state.count < MIN_OBS:
            return 0.0
        std = state.stddev
        if std == 0.0:
            return 0.0
        z = abs(value - state.mean) / std
        return min(1.0, z / _Z_SATURATION)

    def observe_and_score(self, metric: str, value: float) -> float:
        """Convenience: record the observation, then return its score.

        Order matters slightly — we score against PRE-observation stats so a
        single big outlier doesn't dilute itself. The new value is then
        folded into the running stats.
        """
        s = self.score(metric, value)
        self.add_observation(metric, value)
        return s

    def metric_count(self) -> int:
        """How many metrics are currently tracked."""
        return len(self._states)


__all__ = ["MIN_OBS", "StatisticalFallback"]
