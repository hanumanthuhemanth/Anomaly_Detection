"""Tests for InMemoryBaselineStore — construction, get(), from_events()."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.baseline_computer import InMemoryBaselineStore


def test_get_returns_zero_for_missing_bucket() -> None:
    store = InMemoryBaselineStore({})
    # asyncio_mode=auto → calling sync from coroutine context handled by pytest-asyncio
    import asyncio

    mean, std = asyncio.run(store.get(0, 0, "page_view"))
    assert mean == 0.0
    assert std == 0.0


def test_get_returns_stored_stats() -> None:
    import asyncio

    table = {(2, 14, "page_view"): (123.5, 4.2)}
    store = InMemoryBaselineStore(table)
    mean, std = asyncio.run(store.get(2, 14, "page_view"))
    assert mean == pytest.approx(123.5)
    assert std == pytest.approx(4.2)


def test_init_copies_input_table() -> None:
    original = {(0, 0, "x"): (1.0, 2.0)}
    store = InMemoryBaselineStore(original)
    original[(0, 0, "x")] = (999.0, 999.0)
    # Mutating the original after construction must not bleed through.
    assert store.export_for_seeding()[(0, 0, "x")] == (1.0, 2.0)


def test_export_returns_copy_not_alias() -> None:
    store = InMemoryBaselineStore({(1, 12, "ev"): (5.0, 1.0)})
    exported = store.export_for_seeding()
    exported[(1, 12, "ev")] = (0.0, 0.0)
    assert store.export_for_seeding()[(1, 12, "ev")] == (5.0, 1.0)


def test_buckets_property_counts_entries() -> None:
    store = InMemoryBaselineStore({(0, 0, "a"): (1.0, 0.0), (0, 1, "b"): (2.0, 0.0)})
    assert store.buckets == 2


def test_from_events_populates_buckets_from_event_stream() -> None:
    # Build a steady-state stream: 10 page_view events at the same weekday/hour.
    base = datetime(2026, 1, 5, 14, 0, tzinfo=UTC)  # Monday 14:00
    events = [(base + timedelta(seconds=i), "page_view") for i in range(10)]
    store = InMemoryBaselineStore.from_events(events, ["page_view"])

    # The from_events call must populate at least one bucket.
    assert store.buckets >= 1


def test_from_events_skips_events_outside_funnel_list() -> None:
    base = datetime(2026, 1, 5, 14, 0, tzinfo=UTC)
    events = [(base, "page_view"), (base, "irrelevant_event")]
    store = InMemoryBaselineStore.from_events(events, ["page_view"])

    # Only page_view should appear in the baseline keys.
    for _wk, _hr, ev in store.export_for_seeding():
        assert ev == "page_view"


def test_from_events_empty_input_yields_empty_store() -> None:
    store = InMemoryBaselineStore.from_events([], ["page_view"])
    assert store.buckets == 0
