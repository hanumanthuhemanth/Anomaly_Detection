"""T7.7 — stress test the Predictor hot-swap under concurrent scoring.

The Predictor.hot_swap path is atomic (asyncio.Lock around the model
re-bind), and inference runs inside ``asyncio.to_thread`` so the swap
cannot rip the model out from under an in-flight forward pass. This
suite reproduces the worst-case race in fast-forward to confirm the
invariant holds: zero exceptions across N concurrent scoring tasks,
and every score after the swap timestamp must be produced by the new
model's version.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel

from app.detection.statistical_fallback import StatisticalFallback
from app.models.predictor import Predictor
from app.models.versioning import LATEST_FILE, ModelVersionStore

CONCURRENT_SCORERS: int = 32
SCORES_PER_SCORER: int = 50


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir()
    return d


@pytest.fixture
async def predictor(model_dir: Path) -> Predictor:
    torch.manual_seed(1)
    base = HybridAnomalyModel(input_dim=5)
    torch.save(base.state_dict(), model_dir / "model_A.pt")
    (model_dir / LATEST_FILE).write_text("model_A.pt", encoding="utf-8")
    store = ModelVersionStore(model_dir)
    p = Predictor(store, StatisticalFallback())
    await p.load()
    assert p.has_model
    return p


@pytest.fixture
def candidate_state() -> dict[str, torch.Tensor]:
    torch.manual_seed(2)
    return HybridAnomalyModel(input_dim=5).state_dict()


async def _score_loop(
    predictor: Predictor,
    barrier: asyncio.Event,
    out: list[tuple[str, float]],
    errors: list[BaseException],
) -> None:
    """Score `SCORES_PER_SCORER` times; record (version_at_score, score) tuples."""
    x = torch.zeros(1, 3, 5)
    await barrier.wait()
    for _ in range(SCORES_PER_SCORER):
        try:
            score = await predictor.score(x)
        except BaseException as exc:  # noqa: BLE001  (stress test catches anything)
            errors.append(exc)
            return
        out.append((predictor.version, score))


async def test_no_exceptions_during_concurrent_swap(
    predictor: Predictor,
    candidate_state: dict[str, torch.Tensor],
) -> None:
    """N concurrent scoring tasks + one swap mid-run → zero errors."""
    barrier = asyncio.Event()
    errors: list[BaseException] = []
    samples: list[tuple[str, float]] = []
    tasks = [
        asyncio.create_task(_score_loop(predictor, barrier, samples, errors))
        for _ in range(CONCURRENT_SCORERS)
    ]
    barrier.set()
    # Let some scores run with model_A, then swap.
    await asyncio.sleep(0.05)
    await predictor.hot_swap(candidate_state, "model_B.pt")
    await asyncio.gather(*tasks)
    assert errors == []
    assert predictor.version == "model_B.pt"


async def test_post_swap_scores_are_tagged_with_new_version(
    predictor: Predictor,
    candidate_state: dict[str, torch.Tensor],
) -> None:
    """Every sample collected AFTER the swap must report the new version."""
    barrier = asyncio.Event()
    errors: list[BaseException] = []
    samples: list[tuple[str, float]] = []
    tasks = [
        asyncio.create_task(_score_loop(predictor, barrier, samples, errors))
        for _ in range(CONCURRENT_SCORERS)
    ]
    barrier.set()
    await asyncio.sleep(0.05)
    await predictor.hot_swap(candidate_state, "model_B.pt")
    await asyncio.gather(*tasks)
    # Split samples by version; the trailing chunk must all be model_B.
    versions_seen = [v for v, _ in samples]
    assert "model_A.pt" in versions_seen  # at least one A-tagged score
    assert versions_seen[-1] == "model_B.pt"
    # After the first occurrence of model_B no model_A may appear again.
    first_b = versions_seen.index("model_B.pt")
    assert "model_A.pt" not in versions_seen[first_b:]


async def test_swap_to_incompatible_state_dict_raises_and_keeps_old_version(
    predictor: Predictor,
) -> None:
    """A bad state_dict must NOT replace the running model."""
    bad: dict[str, torch.Tensor] = {"not_a_real_key": torch.zeros(1)}
    with pytest.raises((RuntimeError, KeyError)):
        await predictor.hot_swap(bad, "should_not_apply.pt")
    assert predictor.version == "model_A.pt"
    assert predictor.has_model is True


async def test_multiple_sequential_swaps_each_take_effect(
    predictor: Predictor,
) -> None:
    """Confirm the version property is updated on every successful swap."""
    torch.manual_seed(3)
    state_b = HybridAnomalyModel(input_dim=5).state_dict()
    torch.manual_seed(4)
    state_c = HybridAnomalyModel(input_dim=5).state_dict()
    await predictor.hot_swap(state_b, "model_B.pt")
    assert predictor.version == "model_B.pt"
    await predictor.hot_swap(state_c, "model_C.pt")
    assert predictor.version == "model_C.pt"


async def test_score_call_pending_when_swap_happens_does_not_raise(
    predictor: Predictor,
    candidate_state: dict[str, torch.Tensor],
) -> None:
    """The Predictor's internal _swap_lock + per-call eval guard must keep
    a long-running inference safe even when the swap arrives mid-flight."""
    x = torch.zeros(1, 3, 5)
    # Launch many concurrent scores and a swap; gather() must not raise.
    coros = [predictor.score(x) for _ in range(64)]
    coros.append(_swap_after(predictor, candidate_state, 0.01))
    results = await asyncio.gather(*coros, return_exceptions=True)
    for r in results:
        assert not isinstance(r, BaseException), f"unexpected error: {r}"


async def _swap_after(
    predictor: Predictor,
    state: dict[str, torch.Tensor],
    delay: float,
) -> None:
    await asyncio.sleep(delay)
    await predictor.hot_swap(state, "model_late.pt")
