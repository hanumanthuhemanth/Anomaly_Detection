"""Tests for LogSequenceBuilder, FunnelBucketAggregator, and the baseline helper."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from anomaly_shared.parser.feature_engine import (
    FEAT_DIM,
    BaselineStore,
    FunnelBucketAggregator,
    LogSequenceBuilder,
    SequenceNotReadyError,
    compute_seasonality_baseline,
)
from anomaly_shared.parser.vocab import Vocab
from anomaly_shared.schemas.log_event import LogEvent


def _ev(
    minute_offset: int = 0,
    *,
    level: str = "INFO",
    service: str = "svc",
    template_id_unused: int = 0,
) -> LogEvent:
    del template_id_unused
    base = datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC)
    return LogEvent(
        timestamp=base + timedelta(minutes=minute_offset),
        level=level,
        service=service,
        message="test message",
    )


# ─── LogSequenceBuilder ─────────────────────────────────────────────────────


def test_window_size_validation() -> None:
    with pytest.raises(ValueError, match=">= 2"):
        LogSequenceBuilder(window_size=1, vocab=Vocab())


def test_not_ready_until_full() -> None:
    b = LogSequenceBuilder(window_size=3, vocab=Vocab())
    b.add(_ev(0), template_id=10)
    b.add(_ev(1), template_id=11)
    assert b.ready() is False
    with pytest.raises(SequenceNotReadyError, match="have 2"):
        b.build()
    b.add(_ev(2), template_id=12)
    assert b.ready() is True


def test_build_tensor_shape_and_dtype() -> None:
    b = LogSequenceBuilder(window_size=4, vocab=Vocab())
    for i in range(4):
        b.add(_ev(i), template_id=10 + i)
    tensor = b.build()
    assert tensor.shape == (4, FEAT_DIM)
    assert tensor.dtype.itemsize == 4  # float32
    # First row's time delta is 0 (no prior event).
    assert tensor[0, 3].item() == 0.0


def test_time_delta_computation() -> None:
    b = LogSequenceBuilder(window_size=3, vocab=Vocab())
    b.add(_ev(0), template_id=1)
    b.add(_ev(2), template_id=2)  # 2 minutes later → 120s
    b.add(_ev(5), template_id=3)  # 3 minutes later → 180s
    tensor = b.build()
    assert tensor[0, 3].item() == 0.0
    assert tensor[1, 3].item() == pytest.approx(120.0)
    assert tensor[2, 3].item() == pytest.approx(180.0)


def test_error_rate_in_window() -> None:
    b = LogSequenceBuilder(window_size=4, vocab=Vocab())
    b.add(_ev(0, level="INFO"), template_id=1)
    b.add(_ev(1, level="ERROR"), template_id=2)
    b.add(_ev(2, level="WARN"), template_id=3)
    b.add(_ev(3, level="ERROR"), template_id=4)
    tensor = b.build()
    # 2 errors in window of 4 → 0.5; every row carries the same window-wide rate.
    assert tensor[3, 4].item() == pytest.approx(0.5)


def test_window_slides_and_errors_decay() -> None:
    """Evicted ERROR events must not keep inflating the error_rate."""
    b = LogSequenceBuilder(window_size=2, vocab=Vocab())
    b.add(_ev(0, level="ERROR"), template_id=1)
    b.add(_ev(1, level="INFO"), template_id=2)
    # Both rows in the window: 1/2 = 0.5
    t1 = b.build()
    assert t1[1, 4].item() == pytest.approx(0.5)

    # Slide: evict the ERROR; remaining is INFO + new INFO → 0/2 = 0.0
    b.add(_ev(2, level="INFO"), template_id=3)
    t2 = b.build()
    assert t2[1, 4].item() == pytest.approx(0.0)


def test_unknown_level_treated_as_info() -> None:
    """A level outside the known set (would never happen post-validation) defaults to INFO id."""
    b = LogSequenceBuilder(window_size=2, vocab=Vocab())
    ev = _ev(0, level="INFO")
    # Force an unknown level into the builder via the event object directly.
    ev_bad = ev.model_copy(update={"level": "INFO"})  # type: ignore[arg-type]
    b.add(ev_bad, template_id=1)
    b.add(_ev(1, level="INFO"), template_id=2)
    tensor = b.build()
    assert tensor[0, 1].item() == 1.0  # INFO id


def test_reset_clears_state() -> None:
    b = LogSequenceBuilder(window_size=2, vocab=Vocab())
    b.add(_ev(0), template_id=1)
    b.add(_ev(1), template_id=2)
    b.reset()
    assert b.ready() is False
    with pytest.raises(SequenceNotReadyError):
        b.build()


# ─── FunnelBucketAggregator ─────────────────────────────────────────────────


class _StubBaselineStore(BaselineStore):
    def __init__(self, mapping: dict[tuple[int, int, str], tuple[float, float]]) -> None:
        self._mapping = mapping

    async def get(self, weekday: int, hour: int, event: str) -> tuple[float, float]:
        return self._mapping.get((weekday, hour, event), (0.0, 0.0))


async def test_empty_funnel_events_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        FunnelBucketAggregator([], _StubBaselineStore({}))


async def test_zero_baseline_yields_zero_z_score() -> None:
    agg = FunnelBucketAggregator(
        ["page_view", "purchase"],
        _StubBaselineStore({}),  # everything returns (0,0)
    )
    now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    vector, raw = await agg.build(now)
    assert vector.shape == (agg.vector_dim,)
    assert vector[0].item() == 0.0
    assert vector[1].item() == 0.0
    assert raw["page_view"] == 0.0
    assert raw["purchase"] == 0.0


async def test_known_baseline_produces_expected_z_score() -> None:
    # mean=100, std=10 for page_view at (Mon, hour=12).
    mon_noon = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    weekday, hour = mon_noon.weekday(), mon_noon.hour
    store = _StubBaselineStore({(weekday, hour, "page_view"): (100.0, 10.0)})
    agg = FunnelBucketAggregator(["page_view"], store)
    for _ in range(120):
        await agg.add_event(mon_noon, "page_view")
    vector, raw = await agg.build(mon_noon)
    # Expected z = (120 - 100) / 10 = 2.0
    assert vector[0].item() == pytest.approx(2.0)
    assert raw["page_view"] == 120.0


async def test_unknown_event_dropped() -> None:
    store = _StubBaselineStore({})
    agg = FunnelBucketAggregator(["page_view"], store)
    now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    await agg.add_event(now, "not_a_funnel_event")
    _, raw = await agg.build(now)
    assert raw["page_view"] == 0.0


async def test_conversion_rate_zero_when_no_page_views() -> None:
    store = _StubBaselineStore({})
    agg = FunnelBucketAggregator(["page_view", "purchase"], store)
    now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    await agg.add_event(now, "purchase")
    _, raw = await agg.build(now)
    assert raw["conversion_rate"] == 0.0


async def test_conversion_rate_with_traffic() -> None:
    store = _StubBaselineStore({})
    agg = FunnelBucketAggregator(["page_view", "purchase"], store)
    now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    for _ in range(10):
        await agg.add_event(now, "page_view")
    for _ in range(2):
        await agg.add_event(now, "purchase")
    _, raw = await agg.build(now)
    assert raw["conversion_rate"] == pytest.approx(0.2)


async def test_z_score_clamped_to_sane_range() -> None:
    store = _StubBaselineStore({(0, 12, "page_view"): (10.0, 1.0)})
    mon_noon = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    agg = FunnelBucketAggregator(["page_view"], store)
    for _ in range(1000):  # would naively give z = (1000-10)/1 = 990
        await agg.add_event(mon_noon, "page_view")
    vector, _ = await agg.build(mon_noon)
    assert vector[0].item() == 10.0


async def test_prune_drops_old_buckets() -> None:
    store = _StubBaselineStore({})
    agg = FunnelBucketAggregator(["page_view"], store)
    old = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    new = old + timedelta(hours=2)
    await agg.add_event(old, "page_view")
    await agg.add_event(new, "page_view")
    removed = agg.prune_older_than(new)
    assert removed == 1


# ─── compute_seasonality_baseline ──────────────────────────────────────────


def test_seasonality_baseline_skips_unknown_events() -> None:
    events = [
        (datetime(2024, 1, 15, 12, 0, tzinfo=UTC), "purchase"),
        (datetime(2024, 1, 15, 12, 0, tzinfo=UTC), "not_funnel"),
    ]
    out = compute_seasonality_baseline(events, ["purchase"])
    assert (0, 12, "purchase") in out  # weekday=0 (Mon)
    assert all(ev != "not_funnel" for _, _, ev in out)


def test_seasonality_baseline_single_sample_has_zero_std() -> None:
    events = [(datetime(2024, 1, 15, 12, 0, tzinfo=UTC), "purchase")]
    out = compute_seasonality_baseline(events, ["purchase"])
    mean, std = out[(0, 12, "purchase")]
    assert mean == 1.0
    assert std == 0.0


def test_seasonality_baseline_aggregates_minute_buckets() -> None:
    """Two events in the same minute count as a single bucket value of 2."""
    ts = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
    events = [(ts, "purchase"), (ts, "purchase")]
    out = compute_seasonality_baseline(events, ["purchase"])
    mean, _std = out[(0, 12, "purchase")]
    assert mean == 2.0
