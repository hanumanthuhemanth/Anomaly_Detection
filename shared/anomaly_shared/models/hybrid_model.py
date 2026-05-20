"""LSTM + Transformer hybrid anomaly model.

Architecture (shared between trainer and detector):

    input [B, T, D_in]
        │
        ├─▶ LSTM (D_in → H, num_layers=2, batch_first)        ← base, frozen post-deploy
        │       │
        │       ▼
        │   TransformerEncoderLayer (d_model=H, nhead=4)       ← base, frozen post-deploy
        │       │
        │       ▼
        │   customer_layer: Linear(H → H) + GELU              ← fine-tuned weekly
        │       │
        │       ├─▶ scorer:        Linear(H → 1) → Sigmoid     [B, 1] anomaly score
        │       └─▶ reconstructor: Linear(H → D_in) (optional) [B, T, D_in]

The trainer trains end-to-end with reconstruction loss (self-supervised on
normal logs). The detector loads the same architecture, freezes LSTM +
attention base, and fine-tunes only ``customer_layer`` + ``scorer`` weekly.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import nn

INPUT_DIM_DEFAULT: Final[int] = 5
HIDDEN_DIM_DEFAULT: Final[int] = 256
LSTM_LAYERS_DEFAULT: Final[int] = 2
N_HEADS_DEFAULT: Final[int] = 4
FF_DIM_DEFAULT: Final[int] = 512
DROPOUT_DEFAULT: Final[float] = 0.1

# ── Funnel-model hyperparameters (smaller capacity for the smaller feature
#    dim). Used by BOTH the trainer (anomaly_base_model_trainer.funnel_trainer)
#    and the detector (app.lifespan when instantiating the funnel Predictor).
#    Keeping them in one place prevents the trainer/detector drift that
#    would otherwise surface only at state_dict load time. ─────────────────
FUNNEL_HIDDEN_DIM: Final[int] = 64
FUNNEL_LSTM_LAYERS: Final[int] = 1
FUNNEL_N_HEADS_SMALL: Final[int] = 2   # when input_dim < FUNNEL_N_HEADS_BOUNDARY
FUNNEL_N_HEADS_LARGE: Final[int] = 4
FUNNEL_N_HEADS_BOUNDARY: Final[int] = 32


def funnel_n_heads(input_dim: int) -> int:
    """Return the n_heads the funnel model should use for ``input_dim``."""
    return FUNNEL_N_HEADS_SMALL if input_dim < FUNNEL_N_HEADS_BOUNDARY else FUNNEL_N_HEADS_LARGE


# Clamp inputs to a sane range so NaN/Inf upstream can't blow up training.
_INF_CLAMP: Final[float] = 1e6


class HybridAnomalyModel(nn.Module):
    """Self-supervised LSTM + Transformer anomaly model."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM_DEFAULT,
        hidden_dim: int = HIDDEN_DIM_DEFAULT,
        lstm_layers: int = LSTM_LAYERS_DEFAULT,
        n_heads: int = N_HEADS_DEFAULT,
        ff_dim: int = FF_DIM_DEFAULT,
        dropout: float = DROPOUT_DEFAULT,
    ) -> None:
        """Build the model.

        Args:
            input_dim: Feature dim per time step (matches feature_engine.FEAT_DIM).
            hidden_dim: Hidden size for LSTM, transformer d_model, and the
                customer layer. Must be divisible by ``n_heads``.
            lstm_layers: Number of stacked LSTM layers. Dropout is forced to 0
                when this is 1 to silence the PyTorch warning.
            n_heads: Multi-head attention head count.
            ff_dim: Transformer feed-forward inner dim.
            dropout: Dropout rate used in LSTM (when stacked) and Transformer.
        """
        super().__init__()
        if hidden_dim % n_heads != 0:
            msg = f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})"
            raise ValueError(msg)
        if input_dim <= 0 or hidden_dim <= 0 or lstm_layers <= 0:
            msg = "input_dim, hidden_dim, lstm_layers must all be > 0"
            raise ValueError(msg)
        if not 0.0 <= dropout < 1.0:
            msg = f"dropout must be in [0, 1), got {dropout}"
            raise ValueError(msg)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        # ── Base layers ──────────────────────────────────────────────────
        lstm_dropout = dropout if lstm_layers > 1 else 0.0
        self.lstm: nn.LSTM = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.attention: nn.TransformerEncoderLayer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        # ── Customer head (fine-tuned weekly) ────────────────────────────
        self.customer_layer: nn.Linear = nn.Linear(hidden_dim, hidden_dim)
        self.customer_activation: nn.GELU = nn.GELU()
        self.scorer: nn.Linear = nn.Linear(hidden_dim, 1)
        self.reconstructor: nn.Linear = nn.Linear(hidden_dim, input_dim)

    # ── Freezing / unfreezing ────────────────────────────────────────────

    def freeze_base(self) -> None:
        """Set requires_grad=False on the LSTM + attention base layers.

        Called by the detector's weekly fine-tune (T7.x) so only the customer
        layer and scorer adapt to customer-specific drift.
        """
        for param in self.lstm.parameters():
            param.requires_grad = False
        for param in self.attention.parameters():
            param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Inverse of freeze_base(); used by the base-model trainer."""
        for param in self.parameters():
            param.requires_grad = True

    # ── Forward ──────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        *,
        src_key_padding_mask: torch.Tensor | None = None,
        reconstruct: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run a forward pass.

        Args:
            x: shape ``[B, T, input_dim]``, float32.
            src_key_padding_mask: optional bool mask of shape ``[B, T]`` where
                True entries are *padding* (and should be ignored by attention).
            reconstruct: when True, also return the reconstruction (used by the
                base-model trainer's MSE loss).

        Returns:
            ``score`` of shape ``[B, 1]`` if reconstruct is False, otherwise
            ``(score, reconstruction)`` with reconstruction shape ``[B, T,
            input_dim]``.
        """
        if x.dim() != 3:  # noqa: PLR2004
            msg = f"input must be 3-D [B, T, input_dim], got shape {tuple(x.shape)}"
            raise ValueError(msg)
        if x.shape[-1] != self.input_dim:
            msg = (
                f"last dim must be {self.input_dim} (input_dim), "
                f"got {x.shape[-1]} in shape {tuple(x.shape)}"
            )
            raise ValueError(msg)

        # NaN/Inf guard at the entry — never let bad data poison gradients.
        x = torch.nan_to_num(x, nan=0.0, posinf=_INF_CLAMP, neginf=-_INF_CLAMP)

        lstm_out, _ = self.lstm(x)  # [B, T, H]
        encoded = self.attention(lstm_out, src_key_padding_mask=src_key_padding_mask)  # [B, T, H]

        # Pool the sequence — use the last non-padded step. When no padding
        # mask is supplied we use the literal last position.
        if src_key_padding_mask is None:
            pooled = encoded[:, -1, :]  # [B, H]
        else:
            # mask True == padded; find the last non-padded index per row.
            seq_lens = (~src_key_padding_mask).sum(dim=1)  # [B]
            seq_lens = seq_lens.clamp(min=1)
            last_idx = (seq_lens - 1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, encoded.size(-1))
            pooled = encoded.gather(1, last_idx).squeeze(1)  # [B, H]

        customer = self.customer_activation(self.customer_layer(pooled))  # [B, H]
        score = torch.sigmoid(self.scorer(customer))  # [B, 1]

        if not reconstruct:
            return score

        # Reconstruction: project the per-time-step hidden states back to input_dim.
        recon = self.reconstructor(encoded)  # [B, T, input_dim]
        return score, recon


__all__ = [
    "DROPOUT_DEFAULT",
    "FF_DIM_DEFAULT",
    "HIDDEN_DIM_DEFAULT",
    "INPUT_DIM_DEFAULT",
    "LSTM_LAYERS_DEFAULT",
    "N_HEADS_DEFAULT",
    "HybridAnomalyModel",
]
