"""Customer-layer fine-tuner.

Freezes the base LSTM + Transformer and trains only the customer layer +
scorer on the last ``fine_tuner_lookback_hours`` of raw log sequences.
The caller (T7.5 orchestrator) compares the returned metrics to the
incumbent and decides whether to swap.

Evaluation: we hold out a slice of the collected sequences as a
validation set and score them with both the OLD model and the NEW model
(only available when training succeeded). The metric reported as
``far_before`` / ``far_after`` is the fraction of validation sequences
whose anomaly score exceeds the configured threshold. A lower value
means the model would fire fewer alarms on representative traffic.

A formal FAR-on-labeled-alerts metric would require replaying the
exact sequence each alert was scored on; the detector does not persist
that today. The validation-set proxy is the best signal we can produce
in-process without additional storage.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.feature_engine import FEAT_DIM, LogSequenceBuilder
from anomaly_shared.schemas.log_event import LogEvent
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from app.parser.log_router import RAW_STREAM

if TYPE_CHECKING:
    from anomaly_shared.parser.drain3_parser import Drain3Parser
    from anomaly_shared.parser.vocab import Vocab

    from app.config import Settings
    from app.models.predictor import Predictor
    from app.storage.redis_client import RedisClient

_logger = logging.getLogger(__name__)

_DEFAULT_SEED: int = 42
_RAW_STREAM_PAGE: int = 50_000
_BATCH_SIZE: int = 32
_VAL_FRACTION: float = 0.2


class FineTuneMetrics(BaseModel):
    """Outcome of one fine-tune attempt — what the orchestrator logs + decides on."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    samples_used: int = Field(ge=0)
    val_samples: int = Field(ge=0)
    epochs_run: int = Field(ge=0)
    training_duration_sec: float = Field(ge=0.0)
    final_loss: float = Field(ge=0.0)
    far_before: float = Field(ge=0.0, le=1.0)
    far_after: float = Field(ge=0.0, le=1.0)
    skipped: bool
    reason: str | None = None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (legacy seed is intentional for reproducibility)
    torch.manual_seed(seed)


def _trainable_params(model: HybridAnomalyModel) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def _assert_only_customer_unfrozen(model: HybridAnomalyModel) -> None:
    """Verify ``freeze_base()`` left only customer + scorer trainable."""
    base = (
        *model.lstm.parameters(),
        *model.attention.parameters(),
    )
    head = (
        *model.customer_layer.parameters(),
        *model.scorer.parameters(),
        *model.reconstructor.parameters(),
    )
    for p in base:
        if p.requires_grad:
            msg = "freeze_base() left base parameters trainable"
            raise RuntimeError(msg)
    for p in head:
        if not p.requires_grad:
            msg = "freeze_base() unexpectedly froze head parameters"
            raise RuntimeError(msg)


def _split_train_val(
    sequences: list[torch.Tensor],
    rng: random.Random,
    val_fraction: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if len(sequences) < 2:  # noqa: PLR2004
        return sequences, []
    indices = list(range(len(sequences)))
    rng.shuffle(indices)
    val_count = max(1, int(len(sequences) * val_fraction))
    val_idx = set(indices[:val_count])
    train = [sequences[i] for i in indices[val_count:]]
    val = [sequences[i] for i in indices[:val_count]]
    _ = val_idx  # iteration helper not needed after split
    return train, val


def _alarm_rate(model: HybridAnomalyModel, val: list[torch.Tensor], threshold: float) -> float:
    """Fraction of validation sequences scoring above ``threshold``."""
    if not val:
        return 0.0
    model.eval()
    above = 0
    with torch.no_grad():
        for seq in val:
            x = seq.unsqueeze(0)
            out = cast("torch.Tensor", model(x))
            score = float(out.view(-1)[0].item())
            if score > threshold:
                above += 1
    return above / len(val)


def _train_loop(
    model: HybridAnomalyModel,
    train: list[torch.Tensor],
    *,
    epochs: int,
    lr: float,
    grad_clip: float,
) -> float:
    """Run ``epochs`` MSE-reconstruction epochs; returns the final mean loss."""
    optim = torch.optim.Adam(_trainable_params(model), lr=lr)
    loss_fn = nn.MSELoss()
    final_loss = 0.0
    for epoch in range(epochs):
        model.train()
        epoch_losses: list[float] = []
        # Shuffle each epoch for stochasticity.
        order = list(range(len(train)))
        random.shuffle(order)
        for start in range(0, len(order), _BATCH_SIZE):
            batch_idx = order[start : start + _BATCH_SIZE]
            batch = torch.stack([train[i] for i in batch_idx])
            batch = torch.nan_to_num(batch, nan=0.0, posinf=1e6, neginf=-1e6)
            _score, recon = cast(
                "tuple[torch.Tensor, torch.Tensor]",
                model(batch, reconstruct=True),
            )
            loss = loss_fn(recon, batch)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(_trainable_params(model), max_norm=grad_clip)
            optim.step()
            epoch_losses.append(float(loss.item()))
            del batch, recon, loss
        final_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        _logger.info(
            "fine_tuner_epoch",
            extra={"epoch": epoch, "mean_loss": final_loss},
        )
    return final_loss


class FineTuner:
    """Build training sequences, run fine-tune, and return (state_dict, metrics)."""

    def __init__(  # noqa: PLR0913
        self,
        predictor: Predictor,
        redis: RedisClient,
        vocab: Vocab,
        parser: Drain3Parser,
        settings: Settings,
        *,
        lookback_hours: int = 24 * 7,
        max_samples: int = 5_000,
    ) -> None:
        """Wire the dependencies needed to read + build sequences and train."""
        self._predictor = predictor
        self._redis = redis
        self._vocab = vocab
        self._parser = parser
        self._settings = settings
        self._lookback_hours = lookback_hours
        self._max_samples = max_samples

    async def fine_tune(
        self,
        *,
        now: datetime | None = None,
        threshold: float | None = None,
    ) -> tuple[dict[str, torch.Tensor] | None, FineTuneMetrics]:
        """Collect sequences, train, evaluate, and return the candidate state_dict."""
        moment = now if now is not None else datetime.now(tz=UTC)
        eval_threshold = threshold if threshold is not None else self._settings.anomaly_threshold

        sequences = await self._collect_sequences(moment)
        if len(sequences) < self._settings.fine_tuner_min_samples:
            _logger.warning(
                "fine_tuner_insufficient_samples",
                extra={
                    "collected": len(sequences),
                    "min_required": self._settings.fine_tuner_min_samples,
                },
            )
            return self._predictor.snapshot_state_dict(), FineTuneMetrics(
                samples_used=len(sequences),
                val_samples=0,
                epochs_run=0,
                training_duration_sec=0.0,
                final_loss=0.0,
                far_before=0.0,
                far_after=0.0,
                skipped=True,
                reason="insufficient_samples",
            )

        return await asyncio.to_thread(self._run_training, sequences, eval_threshold)

    # ── internal ────────────────────────────────────────────────────────

    def _run_training(
        self,
        sequences: list[torch.Tensor],
        threshold: float,
    ) -> tuple[dict[str, torch.Tensor], FineTuneMetrics]:
        _seed_everything(_DEFAULT_SEED)
        rng = random.Random(_DEFAULT_SEED)  # noqa: S311  (non-crypto split)
        train, val = _split_train_val(sequences, rng, _VAL_FRACTION)

        old_state = self._predictor.snapshot_state_dict()
        old_model = HybridAnomalyModel(input_dim=self._predictor.input_dim)
        if old_state is not None:
            old_model.load_state_dict(old_state)
        old_model.eval()
        far_before = _alarm_rate(old_model, val, threshold)

        candidate = HybridAnomalyModel(input_dim=self._predictor.input_dim)
        if old_state is not None:
            candidate.load_state_dict(old_state)
        candidate.freeze_base()
        _assert_only_customer_unfrozen(candidate)

        start = time.monotonic()
        final_loss = _train_loop(
            candidate,
            train,
            epochs=self._settings.retrain_epochs,
            lr=self._settings.retrain_lr,
            grad_clip=self._settings.fine_tuner_grad_clip,
        )
        duration = time.monotonic() - start

        far_after = _alarm_rate(candidate, val, threshold)

        new_state = {k: v.detach().clone() for k, v in candidate.state_dict().items()}
        return new_state, FineTuneMetrics(
            samples_used=len(train),
            val_samples=len(val),
            epochs_run=self._settings.retrain_epochs,
            training_duration_sec=duration,
            final_loss=final_loss,
            far_before=far_before,
            far_after=far_after,
            skipped=False,
        )

    async def _collect_sequences(self, moment: datetime) -> list[torch.Tensor]:
        cutoff_ms = int((moment - timedelta(hours=self._lookback_hours)).timestamp() * 1000)
        entries = await self._redis.xrange(
            RAW_STREAM,
            min_id=f"{cutoff_ms}-0",
            count=_RAW_STREAM_PAGE,
        )

        builders: dict[str, LogSequenceBuilder] = {}
        out: list[torch.Tensor] = []
        for _entry_id, fields in entries:
            event = _decode_event(fields)
            if event is None:
                continue
            template_id = await self._template_id_for(event.message)
            builder = builders.setdefault(
                event.service,
                LogSequenceBuilder(self._settings.log_window_size, self._vocab),
            )
            builder.add(event, template_id)
            if not builder.ready():
                continue
            out.append(builder.build())
            if len(out) >= self._max_samples:
                break
        return out

    async def _template_id_for(self, message: str) -> int:
        try:
            template_id, _ = await self._parser.parse_async(message)
        except Exception:
            _logger.exception("fine_tuner_parse_failed")
            return 0
        return template_id


def _decode_event(fields: dict[bytes, bytes]) -> LogEvent | None:
    raw: dict[str, Any] = {
        "timestamp": fields.get(b"timestamp", b"").decode(),
        "level": fields.get(b"level", b"INFO").decode(),
        "service": fields.get(b"service", b"").decode(),
        "message": fields.get(b"message", b"").decode(),
    }
    user_id = fields.get(b"user_id", b"").decode()
    if user_id:
        raw["user_id"] = user_id
    session_id = fields.get(b"session_id", b"").decode()
    if session_id:
        raw["session_id"] = session_id
    event_name = fields.get(b"event_name", b"").decode()
    if event_name:
        raw["event_name"] = event_name
    try:
        return LogEvent.model_validate(raw)
    except Exception:
        _logger.exception("fine_tuner_decode_failed")
        return None


__all__ = ["FEAT_DIM", "FineTuneMetrics", "FineTuner"]
