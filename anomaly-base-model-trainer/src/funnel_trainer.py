"""Funnel-anomaly model trainer.

Reuses ``HybridAnomalyModel`` with a smaller input dim (one feature per
funnel event + conversion_rate + error_rate). Produces:
    - trained model (state_dict)
    - seasonality baseline dict (mean/std per weekday/hour/event)
    - training metrics

Skipped entirely (returns None) when the input contains no funnel events;
the trainer's CLI uses ``--skip-funnel`` to make this explicit.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from anomaly_shared.models.hybrid_model import (
    FUNNEL_HIDDEN_DIM,
    FUNNEL_LSTM_LAYERS,
    HybridAnomalyModel,
    funnel_n_heads,
)
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from src.baseline_computer import InMemoryBaselineStore
from src.log_trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EARLY_STOP_PATIENCE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_LR_PATIENCE,
    MIN_TRAIN_SAMPLES,
    VAL_FRACTION,
    EpochMetrics,
    TrainingDivergedError,
    TrainMetrics,
    _seed_everything,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    from anomaly_shared.schemas.log_event import LogEvent

_logger = logging.getLogger(__name__)

WINDOW_MINUTES: int = 30


class NoFunnelEventsError(ValueError):
    """Raised when the input contains no funnel events at all."""


def _build_funnel_vectors(
    events: list[LogEvent],
    funnel_events: list[str],
) -> tuple[InMemoryBaselineStore, torch.Tensor, int]:
    """Compute the in-memory baseline and stack per-minute vectors into windows.

    Returns ``(baseline_store, windows_tensor, feat_dim)``.
    """
    # Gather (timestamp, event_name) for baseline computation.
    typed_events: list[tuple[datetime, str]] = [
        (e.timestamp, e.event_name)
        for e in events
        if e.event_name is not None and e.event_name in funnel_events
    ]
    if not typed_events:
        msg = (
            "no funnel events present in input — cannot train funnel model. "
            "Pass --skip-funnel to bypass."
        )
        raise NoFunnelEventsError(msg)

    baseline = InMemoryBaselineStore.from_events(typed_events, funnel_events)

    # Build per-minute vectors against the baseline directly (sync — fast).
    counts_per_minute: dict[datetime, dict[str, int]] = {}
    for ts, ev in typed_events:
        bucket = ts.replace(second=0, microsecond=0)
        slot = counts_per_minute.setdefault(bucket, dict.fromkeys(funnel_events, 0))
        slot[ev] = slot.get(ev, 0) + 1

    sorted_buckets = sorted(counts_per_minute.keys())
    feat_dim = len(funnel_events) + 2  # +conversion_rate +error_rate

    # Build per-minute z-scored vector + conversion + error stub (0 from training data).
    per_minute_vectors: list[list[float]] = []
    for bucket in sorted_buckets:
        slot = counts_per_minute[bucket]
        weekday = bucket.weekday()
        hour = bucket.hour
        row: list[float] = []
        for ev in funnel_events:
            mean, std = baseline.export_for_seeding().get((weekday, hour, ev), (0.0, 0.0))
            value = slot.get(ev, 0)
            z = (value - mean) / max(std, 1e-6) if std > 0 else 0.0
            row.append(float(np.clip(z, -10.0, 10.0)))
        pv = slot.get("page_view", 0)
        purchase = slot.get("purchase", 0)
        row.append(purchase / pv if pv > 0 else 0.0)
        row.append(0.0)  # error_rate placeholder at training time
        per_minute_vectors.append(row)

    # Slide a WINDOW_MINUTES window over per_minute_vectors.
    if len(per_minute_vectors) < WINDOW_MINUTES:
        msg = (
            f"too few minute-buckets to form even one window: "
            f"have {len(per_minute_vectors)}, need {WINDOW_MINUTES}"
        )
        raise NoFunnelEventsError(msg)

    windows: list[list[list[float]]] = []
    buffer: deque[list[float]] = deque(maxlen=WINDOW_MINUTES)
    for row in per_minute_vectors:
        buffer.append(row)
        if len(buffer) == WINDOW_MINUTES:
            windows.append([list(r) for r in buffer])
    return baseline, torch.tensor(windows, dtype=torch.float32), feat_dim


def train_funnel_model(
    events: Iterable[LogEvent],
    funnel_events: list[str],
    *,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    device: str = "cpu",
    seed: int = 42,
    early_stop_patience: int = DEFAULT_EARLY_STOP_PATIENCE,
) -> tuple[HybridAnomalyModel, InMemoryBaselineStore, TrainMetrics]:
    """Train a funnel-anomaly model + return the seasonality store."""
    _seed_everything(seed)
    torch_device = torch.device(device)

    materialized = list(events)
    if not funnel_events:
        msg = "funnel_events must not be empty"
        raise ValueError(msg)

    baseline, data, feat_dim = _build_funnel_vectors(materialized, funnel_events)
    if len(data) < MIN_TRAIN_SAMPLES:
        msg = f"too few funnel windows: have {len(data)}, need >= {MIN_TRAIN_SAMPLES}"
        raise NoFunnelEventsError(msg)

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
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # Funnel hyperparameters are defined in shared/.../hybrid_model so both
    # the trainer and the detector instantiate the model with the same
    # dimensions — avoiding the state_dict shape-mismatch the detector
    # otherwise sees at startup.
    model = HybridAnomalyModel(
        input_dim=feat_dim,
        hidden_dim=FUNNEL_HIDDEN_DIM,
        n_heads=funnel_n_heads(feat_dim),
        lstm_layers=FUNNEL_LSTM_LAYERS,
    ).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=DEFAULT_LR_PATIENCE)
    mse = nn.MSELoss()

    metrics = TrainMetrics(total_sequences=len(data))
    best_val = math.inf
    stale = 0

    for epoch in range(1, epochs + 1):
        start = perf_counter()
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
                msg = f"funnel training diverged at epoch {epoch}"
                raise TrainingDivergedError(msg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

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
        cur_lr = float(optimizer.param_groups[0]["lr"])
        metrics.epochs.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                epoch_time_sec=perf_counter() - start,
                lr=cur_lr,
            ),
        )
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            stale = 0
        else:
            stale += 1
            if stale >= early_stop_patience:
                metrics.early_stopped = True
                break

    metrics.final_train_loss = metrics.epochs[-1].train_loss if metrics.epochs else float("nan")
    metrics.final_val_loss = metrics.epochs[-1].val_loss if metrics.epochs else float("nan")
    return model.cpu(), baseline, metrics


__all__ = ["WINDOW_MINUTES", "NoFunnelEventsError", "train_funnel_model"]
