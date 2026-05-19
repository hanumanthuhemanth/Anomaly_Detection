"""Tests for /dashboard/model/versions and /dashboard/model/rollback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.dashboard.model_router import router as model_router
from app.detection.statistical_fallback import StatisticalFallback
from app.models.predictor import FALLBACK_VERSION, Predictor
from app.models.versioning import LATEST_FILE, ModelVersionStore
from app.security.jwt import create_access_token

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


def _save_real_model(model_dir: Path, name: str) -> Path:
    """Persist a real HybridAnomalyModel state_dict so Predictor.load succeeds."""
    model = HybridAnomalyModel()
    target = model_dir / name
    torch.save(model.state_dict(), target)
    return target


def _save_dummy(model_dir: Path, name: str) -> Path:
    """Persist a torch-loadable dict that does NOT match the architecture."""
    target = model_dir / name
    torch.save({"unrelated": torch.tensor([1.0])}, target)
    return target


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "test-api-key-32-hex-chars-AAAAAAAAAAAAAAAAA")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "u")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")
    monkeypatch.setenv("EMAIL_TO", "to@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "hist"))
    monkeypatch.setenv("ALLOWED_IPS", "")
    monkeypatch.setenv("ENV", "dev")


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir()
    return d


@pytest.fixture
def version_store(model_dir: Path) -> ModelVersionStore:
    return ModelVersionStore(model_dir)


@pytest.fixture
def predictor(version_store: ModelVersionStore) -> Predictor:
    return Predictor(version_store, StatisticalFallback())


@pytest.fixture
def app_(
    version_store: ModelVersionStore,
    predictor: Predictor,
) -> FastAPI:
    app = FastAPI()
    app.state.version_store = version_store
    app.state.predictor = predictor
    app.include_router(model_router)
    return app


@pytest.fixture
async def client(app_: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app_)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _auth() -> dict[str, str]:
    token = create_access_token("admin")
    return {"Authorization": f"Bearer {token}"}


# ── /model/versions ─────────────────────────────────────────────────────


async def test_versions_requires_jwt(client: AsyncClient) -> None:
    r = await client.get("/dashboard/model/versions")
    assert r.status_code == 401


async def test_versions_empty(client: AsyncClient) -> None:
    r = await client.get("/dashboard/model/versions", headers=_auth())
    assert r.status_code == 200
    assert r.json() == []


async def test_versions_lists_pt_files(
    client: AsyncClient,
    model_dir: Path,
) -> None:
    _save_dummy(model_dir, "model_20260101_weekly.pt")
    _save_dummy(model_dir, "model_20260102_weekly.pt")
    r = await client.get("/dashboard/model/versions", headers=_auth())
    body = r.json()
    assert len(body) == 2
    names = {v["name"] for v in body}
    assert names == {"model_20260101_weekly.pt", "model_20260102_weekly.pt"}
    for v in body:
        assert v["size_bytes"] > 0
        assert "mtime" in v
        assert v["is_current"] is False  # no latest.txt set


async def test_versions_marks_current(
    client: AsyncClient,
    model_dir: Path,
) -> None:
    _save_dummy(model_dir, "model_a.pt")
    _save_dummy(model_dir, "model_b.pt")
    (model_dir / LATEST_FILE).write_text("model_a.pt", encoding="utf-8")
    body = (await client.get("/dashboard/model/versions", headers=_auth())).json()
    current = {v["name"]: v["is_current"] for v in body}
    assert current["model_a.pt"] is True
    assert current["model_b.pt"] is False


async def test_versions_ignores_non_pt_files(
    client: AsyncClient,
    model_dir: Path,
) -> None:
    _save_dummy(model_dir, "model_a.pt")
    (model_dir / "vocab.json").write_text("{}", encoding="utf-8")
    body = (await client.get("/dashboard/model/versions", headers=_auth())).json()
    names = {v["name"] for v in body}
    assert names == {"model_a.pt"}


# ── /model/rollback ─────────────────────────────────────────────────────


async def test_rollback_requires_jwt(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        json={"version": "model_a.pt", "confirm": True},
    )
    assert r.status_code == 401


async def test_rollback_requires_confirm(
    client: AsyncClient,
    model_dir: Path,
) -> None:
    _save_real_model(model_dir, "model_a.pt")
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "model_a.pt", "confirm": False},
    )
    assert r.status_code == 400
    assert "confirm" in r.json()["detail"].lower()


async def test_rollback_missing_body_returns_422(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={},
    )
    assert r.status_code == 422


async def test_rollback_missing_version_returns_422(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"confirm": True},
    )
    assert r.status_code == 422


async def test_rollback_extra_fields_rejected(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "x.pt", "confirm": True, "ignored": "y"},
    )
    assert r.status_code == 422


async def test_rollback_unknown_version_returns_400(
    client: AsyncClient,
) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "no_such_model.pt", "confirm": True},
    )
    assert r.status_code == 400


async def test_rollback_succeeds_with_real_model(
    client: AsyncClient,
    model_dir: Path,
    predictor: Predictor,
) -> None:
    _save_real_model(model_dir, "model_a.pt")
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "model_a.pt", "confirm": True},
    )
    assert r.status_code == 200
    assert r.json()["version"] == "model_a.pt"
    assert predictor.version == "model_a.pt"
    assert predictor.has_model is True


async def test_rollback_fails_when_load_falls_back(
    client: AsyncClient,
    model_dir: Path,
    predictor: Predictor,
) -> None:
    # Start with a real model loaded so we have a known-good "previous"
    # to revert to.
    _save_real_model(model_dir, "model_real.pt")
    (model_dir / LATEST_FILE).write_text("model_real.pt", encoding="utf-8")
    await predictor.load()
    assert predictor.version == "model_real.pt"

    # Now save a dummy that will load_state_dict fail (shape mismatch).
    _save_dummy(model_dir, "model_dummy.pt")
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "model_dummy.pt", "confirm": True},
    )
    assert r.status_code == 500
    # latest.txt reverted; predictor loaded the previous good model.
    latest_text = (model_dir / LATEST_FILE).read_text(encoding="utf-8").strip()
    assert latest_text == "model_real.pt"
    assert predictor.version == "model_real.pt"


async def test_rollback_fails_no_previous_no_revert(
    client: AsyncClient,
    model_dir: Path,
    predictor: Predictor,
) -> None:
    """When no previous version exists, hot-swap failure surfaces 500 but
    there is nothing to revert to."""
    _save_dummy(model_dir, "model_dummy.pt")
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "model_dummy.pt", "confirm": True},
    )
    assert r.status_code == 500
    assert predictor.version == FALLBACK_VERSION


async def test_rollback_oversize_version_rejected(client: AsyncClient) -> None:
    r = await client.post(
        "/dashboard/model/rollback",
        headers=_auth(),
        json={"version": "x" * 500, "confirm": True},
    )
    assert r.status_code == 422
