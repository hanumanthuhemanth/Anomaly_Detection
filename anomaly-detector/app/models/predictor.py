"""Predictor — wraps a HybridAnomalyModel for live scoring with fallback.

When no model file is available, the predictor delegates to a
``StatisticalFallback`` (Z-score-based scorer in app/detection). Inference
is wrapped in ``torch.no_grad`` + ``model.eval()`` so we never accidentally
build gradients in the hot path.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.feature_engine import FEAT_DIM

if TYPE_CHECKING:
    from app.detection.statistical_fallback import StatisticalFallback
    from app.models.versioning import ModelVersionStore

_logger = logging.getLogger(__name__)

INFERENCE_TIMEOUT_SEC: float = 1.0
FALLBACK_VERSION: str = "fallback"


class Predictor:
    """Live anomaly scorer with hot-swap + statistical fallback."""

    def __init__(
        self,
        store: ModelVersionStore,
        fallback: StatisticalFallback,
        device: str = "cpu",
        input_dim: int = FEAT_DIM,
        model_kwargs: dict[str, int] | None = None,
    ) -> None:
        """Hold references to the versioning store + fallback scorer.

        ``model_kwargs`` is forwarded to ``HybridAnomalyModel`` on every
        model construction (load + hot_swap). Use it to override
        ``hidden_dim`` / ``lstm_layers`` / ``n_heads`` so the architecture
        matches the trainer's. The log model uses the defaults; the funnel
        model needs the smaller ``FUNNEL_*`` constants from
        ``anomaly_shared.models.hybrid_model``.
        """
        self._store = store
        self._fallback = fallback
        self._device = torch.device(device)
        self._input_dim = input_dim
        self._model_kwargs: dict[str, int] = dict(model_kwargs or {})
        self._model: HybridAnomalyModel | None = None
        self._version: str = FALLBACK_VERSION
        self._swap_lock = asyncio.Lock()

    def _build_model(self) -> HybridAnomalyModel:
        """Construct a HybridAnomalyModel with this predictor's hyperparameters."""
        return HybridAnomalyModel(input_dim=self._input_dim, **self._model_kwargs).to(self._device)

    @property
    def version(self) -> str:
        """Current model filename, or ``'fallback'`` when no model is loaded."""
        return self._version

    @property
    def has_model(self) -> bool:
        """True iff a real model is currently loaded (not fallback)."""
        return self._model is not None

    @property
    def input_dim(self) -> int:
        """Input feature dim the loaded model expects."""
        return self._input_dim

    @property
    def device(self) -> torch.device:
        """Device the loaded model lives on."""
        return self._device

    def snapshot_state_dict(self) -> dict[str, torch.Tensor] | None:
        """Return a CPU-side clone of the current state_dict, or None in fallback."""
        if self._model is None:
            return None
        return {k: v.detach().clone().cpu() for k, v in self._model.state_dict().items()}

    # ── Load / hot-swap ──────────────────────────────────────────────────

    async def load(self) -> None:
        """Try to load the latest model from the store; remain in fallback if none."""
        async with self._swap_lock:
            state_dict, name = await self._store.load()
            if state_dict is None or name is None:
                self._model = None
                self._version = FALLBACK_VERSION
                _logger.info("predictor_fallback_mode")
                return
            try:
                model = self._build_model()
                model.load_state_dict(state_dict)
                model.eval()
            except (RuntimeError, ValueError):
                # Shape mismatch (architecture changed) — stay in fallback.
                _logger.exception("predictor_load_state_dict_failed", extra={"model_name": name})
                self._model = None
                self._version = FALLBACK_VERSION
                return
            self._model = model
            self._version = name
            _logger.info("predictor_loaded", extra={"model_name": name})

    async def hot_swap(self, state_dict: dict[str, torch.Tensor], version: str) -> None:
        """Replace the in-memory model with ``state_dict`` atomically.

        Validates the new model with a dummy forward pass before swapping;
        raises if the shape doesn't match (no swap performed).
        """
        candidate = self._build_model()
        candidate.load_state_dict(state_dict)
        candidate.eval()
        # Smoke-test with a 1xTxD tensor.
        with torch.no_grad():
            dummy = torch.zeros(1, 2, self._input_dim, device=self._device)
            _ = candidate(dummy)
        async with self._swap_lock:
            self._model = candidate
            self._version = version
            _logger.info("predictor_hot_swap", extra={"model_name": version})

    # ── Score ────────────────────────────────────────────────────────────

    async def score(self, x: torch.Tensor, *, fallback_metric: str = "log") -> float:
        """Return an anomaly score in [0, 1].

        When no model is loaded (``has_model`` is False), uses the
        statistical fallback over the input's last value.

        Inference is bounded by ``INFERENCE_TIMEOUT_SEC``; on timeout we
        log a WARNING and fall back to the statistical scorer for that one
        call so the consumer keeps moving.
        """
        if self._model is None:
            return self._fallback_score(x, fallback_metric)
        try:
            return await asyncio.wait_for(
                self._score_with_model(x),
                timeout=INFERENCE_TIMEOUT_SEC,
            )
        except TimeoutError:
            _logger.warning("predictor_inference_timeout")
            return self._fallback_score(x, fallback_metric)

    async def _score_with_model(self, x: torch.Tensor) -> float:
        """Run the loaded model in a worker thread (PyTorch is CPU-bound)."""
        return await asyncio.to_thread(self._sync_infer, x)

    def _sync_infer(self, x: torch.Tensor) -> float:
        assert self._model is not None
        if x.dim() == 2:  # noqa: PLR2004
            x = x.unsqueeze(0)
        x = x.to(self._device)
        with torch.no_grad():
            self._model.eval()
            out = self._model(x)
        score = float(out.view(-1)[0].item())
        if not (0.0 <= score <= 1.0):
            _logger.warning("predictor_score_out_of_range", extra={"score": score})
            score = max(0.0, min(1.0, score))
        return score

    def _fallback_score(self, x: torch.Tensor, metric: str) -> float:
        """Reduce ``x`` to a scalar and ask the statistical scorer about it."""
        if x.numel() == 0:
            return 0.0
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        # Use the last time-step's mean as a proxy scalar for fallback.
        value = float(x[..., -1, :].mean().item()) if x.dim() >= 2 else float(x.mean().item())  # noqa: PLR2004
        return self._fallback.score(metric, value)


__all__ = ["FALLBACK_VERSION", "INFERENCE_TIMEOUT_SEC", "Predictor"]
