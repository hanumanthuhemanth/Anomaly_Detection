"""Self-supervised log-anomaly model trainer.

Trains a ``HybridAnomalyModel`` on sliding windows of log feature tensors using
reconstruction (MSE) loss — i.e., the model learns to reproduce its input and
"surprise" (high MSE) at inference time is treated as anomaly.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.feature_engine import (
    FEAT_DIM,
    LogSequenceBuilder,
    SequenceNotReadyError,
)
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

if TYPE_CHECKING:
    from collections.abc import Iterable

    from anomaly_shared.parser.drain3_parser import Drain3Parser
    from anomaly_shared.parser.vocab import Vocab
    from anomaly_shared.schemas.log_event import LogEvent

_logger = logging.getLogger(__name__)

DEFAULT_EPOCHS: int = 50
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 1e-3
DEFAULT_EARLY_STOP_PATIENCE: int = 5
DEFAULT_LR_PATIENCE: int = 2
VAL_FRACTION: float = 0.1
MIN_TRAIN_SAMPLES: int = 16


class TrainingDivergedError(RuntimeError):
    """Raised when the training loss becomes NaN (numerical divergence)."""


@dataclass
class EpochMetrics:
    """Per-epoch records emitted by the training loop."""

    epoch: int
    train_loss: float
    val_loss: float
    epoch_time_sec: float
    lr: float


@dataclass
class TrainMetrics:
    """Aggregate metrics returned by ``train_log_model``."""

    epochs: list[EpochMetrics] = field(default_factory=list)
    final_train_loss: float = float("nan")
    final_val_loss: float = float("nan")
    total_sequences: int = 0
    early_stopped: bool = False
    diverged: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the metrics."""
        return {
            "epochs": [
                {
                    "epoch": e.epoch,
                    "train_loss": e.train_loss,
                    "val_loss": e.val_loss,
                    "epoch_time_sec": e.epoch_time_sec,
                    "lr": e.lr,
                }
                for e in self.epochs
            ],
            "final_train_loss": self.final_train_loss,
            "final_val_loss": self.final_val_loss,
            "total_sequences": self.total_sequences,
            "early_stopped": self.early_stopped,
            "diverged": self.diverged,
        }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_sequences(
    events: Iterable[LogEvent],
    parser: Drain3Parser,
    vocab: Vocab,
    window_size: int,
    stride: int,
) -> list[torch.Tensor]:
    """Run events through Drain3 + feature engine and emit windowed tensors.

    Buffers separately per service so a window only spans one service. Slides
    the window by ``stride`` events between emissions.
    """
    builders: dict[str, LogSequenceBuilder] = {}
    sequences: list[torch.Tensor] = []
    counters: dict[str, int] = {}

    for event in events:
        template_id, _ = parser.parse(event.message)
        builder = builders.setdefault(
            event.service,
            LogSequenceBuilder(window_size=window_size, vocab=vocab),
        )
        builder.add(event, template_id=template_id)
        counters[event.service] = counters.get(event.service, 0) + 1
        if builder.ready() and counters[event.service] % stride == 0:
            try:
                sequences.append(builder.build())
            except SequenceNotReadyError:
                continue
    return sequences


def train_log_model(
    events: Iterable[LogEvent],
    parser: Drain3Parser,
    vocab: Vocab,
    *,
    window_size: int = 20,
    stride: int = 1,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    device: str = "cpu",
    seed: int = 42,
    early_stop_patience: int = DEFAULT_EARLY_STOP_PATIENCE,
) -> tuple[HybridAnomalyModel, TrainMetrics]:
    """Train a ``HybridAnomalyModel`` self-supervised on reconstruction loss.

    Returns the trained model on CPU (caller can move to GPU for export) and
    the per-epoch ``TrainMetrics``.
    """
    _seed_everything(seed)
    torch_device = torch.device(device)

    _logger.info("log_trainer_build_sequences_begin")
    sequences = _build_sequences(events, parser, vocab, window_size, stride)
    if len(sequences) < MIN_TRAIN_SAMPLES:
        msg = (
            f"too few sequences for training: have {len(sequences)}, "
            f"need >= {MIN_TRAIN_SAMPLES}. Provide more baseline data."
        )
        raise ValueError(msg)
    _logger.info("log_trainer_sequences_ready", extra={"count": len(sequences)})

    data = torch.stack(sequences)  # [N, window_size, FEAT_DIM]
    assert data.shape[-1] == FEAT_DIM, data.shape

    # Train/val split, reproducible.
    rng = torch.Generator().manual_seed(seed)
    n_val = max(1, int(len(data) * VAL_FRACTION))
    perm = torch.randperm(len(data), generator=rng)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_set = TensorDataset(data[train_idx])
    val_set = TensorDataset(data[val_idx])
    train_loader = DataLoader(
        train_set,
        batch_size=min(batch_size, len(train_set)),
        shuffle=True,
        generator=rng,
        drop_last=False,
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = HybridAnomalyModel(input_dim=FEAT_DIM).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=DEFAULT_LR_PATIENCE)
    mse = nn.MSELoss()

    metrics = TrainMetrics(total_sequences=len(sequences))
    best_val = math.inf
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        epoch_start = perf_counter()

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_losses: list[float] = []
        for (batch,) in train_loader:
            batch = batch.to(torch_device)  # noqa: PLW2901
            optimizer.zero_grad(set_to_none=True)
            output = model(batch, reconstruct=True)
            assert isinstance(output, tuple)
            _, recon = output
            loss = mse(recon, batch)
            if not torch.isfinite(loss):
                metrics.diverged = True
                msg = f"training diverged at epoch {epoch} — loss is non-finite"
                raise TrainingDivergedError(msg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        # ── Val ───────────────────────────────────────────────────────────
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(torch_device)  # noqa: PLW2901
                output = model(batch, reconstruct=True)
                assert isinstance(output, tuple)
                _, recon = output
                val_losses.append(float(mse(recon, batch).item()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else train_loss
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])

        metrics.epochs.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                epoch_time_sec=perf_counter() - epoch_start,
                lr=current_lr,
            ),
        )
        _logger.info(
            "log_trainer_epoch",
            extra={
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": current_lr,
            },
        )

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= early_stop_patience:
                metrics.early_stopped = True
                _logger.info("log_trainer_early_stop", extra={"epoch": epoch})
                break

    metrics.final_train_loss = metrics.epochs[-1].train_loss if metrics.epochs else float("nan")
    metrics.final_val_loss = metrics.epochs[-1].val_loss if metrics.epochs else float("nan")
    return model.cpu(), metrics


async def train_log_model_async(
    *args: object,
    **kwargs: object,
) -> tuple[HybridAnomalyModel, TrainMetrics]:
    """Async wrapper: runs the (blocking) training loop on a worker thread."""
    return await asyncio.to_thread(train_log_model, *args, **kwargs)  # type: ignore[arg-type]


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_EPOCHS",
    "DEFAULT_LR",
    "EpochMetrics",
    "TrainMetrics",
    "TrainingDivergedError",
    "train_log_model",
    "train_log_model_async",
]
