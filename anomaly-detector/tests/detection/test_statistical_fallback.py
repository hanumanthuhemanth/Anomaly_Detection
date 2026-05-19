"""Tests for the StatisticalFallback Z-score scorer."""

from __future__ import annotations

import math

import numpy as np

from app.detection.statistical_fallback import MIN_OBS, StatisticalFallback


def test_zero_score_before_min_obs() -> None:
    f = StatisticalFallback()
    for _ in range(MIN_OBS - 1):
        f.add_observation("svc.errors", 1.0)
    assert f.score("svc.errors", 100.0) == 0.0


def test_score_after_enough_observations() -> None:
    f = StatisticalFallback()
    for _ in range(50):
        f.add_observation("svc.errors", 1.0)
    # Variance is 0 → score is still 0 (no signal).
    assert f.score("svc.errors", 100.0) == 0.0


def test_score_when_stddev_positive() -> None:
    f = StatisticalFallback()
    for v in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0):
        f.add_observation("svc.lat", v)
    score = f.score("svc.lat", 100.0)
    assert 0.0 < score <= 1.0


def test_score_clamped_to_unit_interval() -> None:
    f = StatisticalFallback()
    for v in range(20):
        f.add_observation("svc.lat", float(v))
    score = f.score("svc.lat", 1e9)
    assert score == 1.0


def test_unknown_metric_returns_zero() -> None:
    f = StatisticalFallback()
    assert f.score("never-seen", 42.0) == 0.0


def test_observe_and_score_scores_before_updating() -> None:
    """A single huge outlier should produce a meaningful score even though it
    will be the dominant point after update."""
    f = StatisticalFallback()
    for v in (1.0, 1.1, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0):
        f.add_observation("svc.lat", v)
    s = f.observe_and_score("svc.lat", 10.0)
    assert s > 0.0


def test_max_metrics_cap_drops_new_metrics() -> None:
    f = StatisticalFallback(max_metrics=2)
    f.add_observation("a", 1.0)
    f.add_observation("b", 1.0)
    f.add_observation("c", 1.0)  # should be dropped
    assert f.metric_count() == 2
    # Confirmed by trying to score it.
    for _ in range(50):
        f.add_observation("c", 1.0)
    assert f.score("c", 100.0) == 0.0


def test_nan_inf_ignored() -> None:
    f = StatisticalFallback()
    for _ in range(20):
        f.add_observation("svc.lat", 1.0)
    f.add_observation("svc.lat", float("nan"))  # ignored
    f.add_observation("svc.lat", float("inf"))  # ignored
    assert f.score("svc.lat", float("nan")) == 0.0


def test_welford_matches_numpy_mean_and_std() -> None:
    """Sanity: rolling stats agree with numpy's batch computation."""
    f = StatisticalFallback()
    values = [1.0, 2.5, 3.1, 4.7, 5.2, 6.6, 7.0, 8.1, 9.4, 10.0, 11.2, 12.0]
    for v in values:
        f.add_observation("test", v)
    state = f._states["test"]
    arr = np.array(values)
    assert math.isclose(state.mean, float(arr.mean()), rel_tol=1e-9)
    # Welford gives population variance (ddof=0) by default.
    assert math.isclose(state.variance, float(arr.var(ddof=0)), rel_tol=1e-9)
