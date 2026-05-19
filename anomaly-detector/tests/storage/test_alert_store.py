"""Tests for AlertStore (Redis hot tier + SQLite archive)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from app.detection.alert import Alert
from app.storage.alert_store import AlertStore
from app.storage.redis_client import RedisClient
from app.storage.sqlite_archive import SqliteArchive

if TYPE_CHECKING:
    from fakeredis.aioredis import FakeRedis


def _wrap(fake: FakeRedis) -> RedisClient:
    client = RedisClient("redis://localhost:6379", max_connections=10, timeout_sec=2.0)
    client._client = fake
    return client


def _alert(score: float = 0.95, service: str = "svc", ts_offset: int = 0) -> Alert:
    a = Alert.from_score(
        type="log",
        service=service,
        score=score,
        description="rate spike",
        timestamp=datetime(2024, 1, 15, 10, 0, ts_offset, tzinfo=UTC),
    )
    assert a is not None
    return a


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


async def test_write_and_read_from_redis(fake_redis: FakeRedis, archive: SqliteArchive) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a = _alert()
    await store.write(a)
    loaded = await store.read(a.id)
    assert loaded is not None
    assert loaded.id == a.id
    assert loaded.service == a.service


async def test_read_falls_back_to_archive(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a = _alert(service="svc-archived")
    await archive.insert(a)  # only in cold tier
    loaded = await store.read(a.id)
    assert loaded is not None
    assert loaded.service == "svc-archived"


async def test_read_returns_none_when_absent_everywhere(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a = _alert()
    assert await store.read(a.id) is None


async def test_update_label_in_hot_tier(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a = _alert()
    await store.write(a)
    assert await store.update_label(a.id, "real") is True
    loaded = await store.read(a.id)
    assert loaded is not None
    assert loaded.label == "real"


async def test_update_label_idempotent_in_hot_tier(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a = _alert()
    await store.write(a)
    await store.update_label(a.id, "real")
    # Second call with the same label is a no-op (returns False — nothing changed).
    assert await store.update_label(a.id, "real") is False


async def test_update_label_falls_through_to_archive(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a = _alert()
    await archive.insert(a)  # cold tier only
    assert await store.update_label(a.id, "false") is True
    loaded = await archive.get(str(a.id))
    assert loaded is not None
    assert loaded.label == "false"


async def test_last_alert_ts_returns_iso(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    await store.write(_alert())
    ts = await store.last_alert_ts()
    assert ts is not None
    assert "2024" in ts


async def test_last_alert_ts_none_when_no_alerts(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    assert await store.last_alert_ts() is None


async def test_read_recent_orders_newest_first(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    a1 = _alert(service="a", ts_offset=10)
    a2 = _alert(service="b", ts_offset=30)
    a3 = _alert(service="c", ts_offset=20)
    await store.write(a1)
    await store.write(a2)
    await store.write(a3)
    recent = await store.read_recent(limit=10)
    assert [r.service for r in recent] == ["b", "c", "a"]


async def test_read_recent_pagination(
    fake_redis: FakeRedis,
    archive: SqliteArchive,
) -> None:
    store = AlertStore(_wrap(fake_redis), archive)
    for i in range(5):
        await store.write(_alert(service=f"svc-{i}", ts_offset=i))
    page1 = await store.read_recent(limit=2, offset=0)
    page2 = await store.read_recent(limit=2, offset=2)
    assert len(page1) == 2
    assert len(page2) == 2
    # Pages don't overlap.
    page1_ids = {a.id for a in page1}
    page2_ids = {a.id for a in page2}
    assert page1_ids.isdisjoint(page2_ids)


async def test_archive_query_filters_by_service(archive: SqliteArchive) -> None:
    for i in range(3):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset=i))
    items, total = await archive.query(service="svc-1", limit=10)
    assert total == 1
    assert items[0].service == "svc-1"


async def test_archive_delete_older_than(archive: SqliteArchive) -> None:
    a = _alert(ts_offset=0)
    await archive.insert(a)
    removed = await archive.delete_older_than("2025-01-01T00:00:00+00:00")
    assert removed == 1
    assert await archive.get(str(a.id)) is None
