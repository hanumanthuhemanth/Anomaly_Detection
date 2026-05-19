"""Direct tests for SqliteArchive (Phase 6 cold-tier reader)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.detection.alert import Alert
from app.storage.sqlite_archive import SqliteArchive


def _alert(  # noqa: PLR0913
    *,
    service: str = "svc",
    score: float = 0.95,
    severity: str = "HIGH",
    alert_type: str = "log",
    label: str | None = None,
    ts_offset_min: int = 0,
) -> Alert:
    a = Alert.from_score(
        type=alert_type,  # type: ignore[arg-type]
        service=service,
        score=score,
        description="rate spike",
        timestamp=datetime(2024, 1, 15, 10, ts_offset_min, 0, tzinfo=UTC),
    )
    assert a is not None
    assert a.severity == severity
    if label is not None:
        a.label = label  # type: ignore[assignment]
    return a


@pytest.fixture
def archive(tmp_path: Path) -> SqliteArchive:
    return SqliteArchive(tmp_path / "alerts.db")


async def test_insert_and_get_roundtrip(archive: SqliteArchive) -> None:
    a = _alert()
    await archive.insert(a)
    loaded = await archive.get(str(a.id))
    assert loaded is not None
    assert loaded.id == a.id
    assert loaded.service == a.service
    assert loaded.score == a.score


async def test_get_unknown_returns_none(archive: SqliteArchive) -> None:
    assert await archive.get("00000000-0000-0000-0000-000000000000") is None


async def test_insert_many_bulk(archive: SqliteArchive) -> None:
    rows = [_alert(service=f"svc-{i}", ts_offset_min=i) for i in range(5)]
    count = await archive.insert_many(rows)
    assert count == 5
    items, total = await archive.query(limit=10)
    assert total == 5
    assert len(items) == 5


async def test_insert_many_empty_is_noop(archive: SqliteArchive) -> None:
    assert await archive.insert_many([]) == 0


async def test_insert_is_idempotent_on_id(archive: SqliteArchive) -> None:
    a = _alert()
    await archive.insert(a)
    await archive.insert(a)  # REPLACE — same id, no row explosion
    _, total = await archive.query(limit=10)
    assert total == 1


async def test_schema_creation_is_idempotent(archive: SqliteArchive) -> None:
    """Two ensure_schema cycles must not raise — schema uses IF NOT EXISTS."""
    a = _alert()
    await archive.insert(a)
    await archive.insert(_alert(service="svc-2", ts_offset_min=1))
    items, total = await archive.query(limit=10)
    assert total == 2
    assert len(items) == 2


async def test_query_filter_by_service(archive: SqliteArchive) -> None:
    for i in range(3):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    items, total = await archive.query(service="svc-1", limit=10)
    assert total == 1
    assert items[0].service == "svc-1"


async def test_query_filter_by_severity(archive: SqliteArchive) -> None:
    await archive.insert(_alert(score=0.95, severity="HIGH"))
    await archive.insert(_alert(score=0.80, severity="MEDIUM", ts_offset_min=1))
    await archive.insert(_alert(score=0.65, severity="LOW", ts_offset_min=2))
    items, total = await archive.query(severity="MEDIUM", limit=10)
    assert total == 1
    assert items[0].severity == "MEDIUM"


async def test_query_filter_by_alert_type(archive: SqliteArchive) -> None:
    await archive.insert(_alert(alert_type="log"))
    await archive.insert(_alert(alert_type="funnel", ts_offset_min=1))
    items, total = await archive.query(alert_type="funnel", limit=10)
    assert total == 1
    assert items[0].type == "funnel"


async def test_query_filter_by_label(archive: SqliteArchive) -> None:
    await archive.insert(_alert(label="real"))
    await archive.insert(_alert(label="false", ts_offset_min=1))
    await archive.insert(_alert(label=None, ts_offset_min=2))
    items, total = await archive.query(label="real", limit=10)
    assert total == 1
    assert items[0].label == "real"


async def test_query_date_range(archive: SqliteArchive) -> None:
    for i in range(5):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    items, total = await archive.query(
        date_from="2024-01-15T10:01:00+00:00",
        date_to="2024-01-15T10:03:00+00:00",
        limit=10,
    )
    assert total == 3
    assert {a.service for a in items} == {"svc-1", "svc-2", "svc-3"}


async def test_query_empty_returns_zero_total(archive: SqliteArchive) -> None:
    items, total = await archive.query(service="missing", limit=10)
    assert items == []
    assert total == 0


async def test_query_pagination(archive: SqliteArchive) -> None:
    for i in range(5):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    page1, total1 = await archive.query(limit=2, offset=0)
    page2, total2 = await archive.query(limit=2, offset=2)
    page3, total3 = await archive.query(limit=2, offset=4)
    assert total1 == total2 == total3 == 5
    assert len(page1) == 2
    assert len(page2) == 2
    assert len(page3) == 1
    ids = {a.id for a in (*page1, *page2, *page3)}
    assert len(ids) == 5  # no overlap


async def test_query_orders_by_timestamp_desc(archive: SqliteArchive) -> None:
    for i in range(3):
        await archive.insert(_alert(service=f"svc-{i}", ts_offset_min=i))
    items, _ = await archive.query(limit=10)
    # Newest first → svc-2, svc-1, svc-0.
    assert [a.service for a in items] == ["svc-2", "svc-1", "svc-0"]


async def test_update_label_updates_payload_too(archive: SqliteArchive) -> None:
    a = _alert()
    await archive.insert(a)
    updated = await archive.update_label(str(a.id), "real")
    assert updated is True
    loaded = await archive.get(str(a.id))
    assert loaded is not None
    assert loaded.label == "real"


async def test_update_label_unknown_id_returns_false(archive: SqliteArchive) -> None:
    updated = await archive.update_label(
        "00000000-0000-0000-0000-000000000000",
        "real",
    )
    assert updated is False


async def test_delete_older_than(archive: SqliteArchive) -> None:
    await archive.insert(_alert(ts_offset_min=0))
    await archive.insert(_alert(service="newer", ts_offset_min=5))
    removed = await archive.delete_older_than("2024-01-15T10:03:00+00:00")
    assert removed == 1
    remaining, total = await archive.query(limit=10)
    assert total == 1
    assert remaining[0].service == "newer"


async def test_filters_combine_with_and(archive: SqliteArchive) -> None:
    await archive.insert(_alert(service="a", severity="HIGH", score=0.95))
    await archive.insert(
        _alert(service="a", severity="MEDIUM", score=0.80, ts_offset_min=1),
    )
    await archive.insert(
        _alert(service="b", severity="HIGH", score=0.95, ts_offset_min=2),
    )
    items, total = await archive.query(service="a", severity="HIGH", limit=10)
    assert total == 1
    assert items[0].service == "a"
    assert items[0].severity == "HIGH"
