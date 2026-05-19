"""Tests for ModelVersionStore."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.models.versioning import LATEST_FILE, ModelVersionStore


def _toy_state_dict() -> dict[str, torch.Tensor]:
    return {"layer.weight": torch.zeros(2, 3), "layer.bias": torch.ones(3)}


async def test_save_writes_file_and_updates_latest(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    name = await store.save(_toy_state_dict(), label="initial")
    assert name.endswith(".pt")
    assert (tmp_path / name).exists()
    assert (tmp_path / LATEST_FILE).read_text().strip() == name


async def test_save_refuses_empty_state_dict(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    with pytest.raises(ValueError, match="empty"):
        await store.save({})


async def test_save_does_not_overwrite_same_day(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    a = await store.save(_toy_state_dict(), label="initial")
    b = await store.save(_toy_state_dict(), label="initial")
    assert a != b
    assert (tmp_path / a).exists()
    assert (tmp_path / b).exists()


async def test_load_returns_state_dict_and_name(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    name = await store.save(_toy_state_dict())
    loaded, loaded_name = await store.load()
    assert loaded_name == name
    assert loaded is not None
    assert set(loaded.keys()) == {"layer.weight", "layer.bias"}


async def test_load_returns_none_when_no_latest(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    state, name = await store.load()
    assert state is None
    assert name is None


async def test_load_returns_none_when_pointer_dangles(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    (tmp_path / LATEST_FILE).write_text("model_does_not_exist.pt")
    state, name = await store.load()
    assert state is None
    assert name is None


async def test_load_returns_none_when_pointer_empty(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    (tmp_path / LATEST_FILE).write_text("")
    state, name = await store.load()
    assert state is None
    assert name is None


async def test_rollback_to_known_version(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    first = await store.save(_toy_state_dict(), label="initial")
    second = await store.save(_toy_state_dict(), label="weekly")
    assert store.current_version() == second
    await store.rollback(first)
    assert store.current_version() == first


async def test_rollback_to_unknown_version_raises(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    await store.save(_toy_state_dict())
    with pytest.raises(ValueError, match="unknown"):
        await store.rollback("model_nonexistent.pt")


async def test_rollback_rejects_non_pt_path(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    (tmp_path / "looks_like_model").write_bytes(b"junk")
    with pytest.raises(ValueError, match="unknown"):
        await store.rollback("looks_like_model")


async def test_list_versions_newest_first(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    await store.save(_toy_state_dict(), label="initial")
    await store.save(_toy_state_dict(), label="weekly")
    versions = store.list_versions()
    assert len(versions) == 2
    assert versions[0].mtime >= versions[1].mtime
    assert versions[0].size_bytes > 0


async def test_list_versions_ignores_non_pt(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    await store.save(_toy_state_dict())
    (tmp_path / "stray.txt").write_text("ignore me")
    (tmp_path / "subdir").mkdir()
    assert {v.name for v in store.list_versions()} == {store.current_version()}


async def test_current_version_returns_none_when_no_latest(tmp_path: Path) -> None:
    store = ModelVersionStore(tmp_path)
    assert store.current_version() is None
