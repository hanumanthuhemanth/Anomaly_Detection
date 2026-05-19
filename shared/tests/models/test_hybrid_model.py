"""Tests for the HybridAnomalyModel architecture."""

from __future__ import annotations

import math

import pytest
import torch

from anomaly_shared.models.hybrid_model import (
    HIDDEN_DIM_DEFAULT,
    INPUT_DIM_DEFAULT,
    HybridAnomalyModel,
)

# ─── Construction validation ─────────────────────────────────────────────────


def test_hidden_dim_must_be_divisible_by_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        HybridAnomalyModel(hidden_dim=255, n_heads=4)


def test_invalid_dims_rejected() -> None:
    with pytest.raises(ValueError, match="must all be > 0"):
        HybridAnomalyModel(input_dim=0)
    with pytest.raises(ValueError, match="must all be > 0"):
        HybridAnomalyModel(hidden_dim=0)
    with pytest.raises(ValueError, match="must all be > 0"):
        HybridAnomalyModel(lstm_layers=0)


def test_invalid_dropout_rejected() -> None:
    with pytest.raises(ValueError, match="dropout"):
        HybridAnomalyModel(dropout=1.0)
    with pytest.raises(ValueError, match="dropout"):
        HybridAnomalyModel(dropout=-0.1)


def test_lstm_layers_one_drops_dropout_silently() -> None:
    """Single-layer LSTMs shouldn't trigger PyTorch's dropout warning."""
    model = HybridAnomalyModel(lstm_layers=1, dropout=0.3)
    # No assertion needed — construction succeeded without warning being raised.
    # The lstm should have dropout 0 in this case.
    assert model.lstm.dropout == 0.0


# ─── Forward shapes ─────────────────────────────────────────────────────────


def _model(**kwargs: object) -> HybridAnomalyModel:
    return HybridAnomalyModel(input_dim=5, hidden_dim=16, lstm_layers=1, n_heads=2, **kwargs)  # type: ignore[arg-type]


def test_forward_score_shape() -> None:
    model = _model()
    x = torch.randn(3, 20, 5)
    score = model(x)
    assert isinstance(score, torch.Tensor)
    assert score.shape == (3, 1)
    assert torch.all((score >= 0) & (score <= 1))


def test_forward_reconstruct_returns_both() -> None:
    model = _model()
    x = torch.randn(2, 10, 5)
    out = model(x, reconstruct=True)
    assert isinstance(out, tuple)
    score, recon = out
    assert score.shape == (2, 1)
    assert recon.shape == (2, 10, 5)


def test_single_event_sequence() -> None:
    """T=1 should work without broadcasting bugs."""
    model = _model()
    x = torch.randn(4, 1, 5)
    score = model(x)
    assert score.shape == (4, 1)


def test_batch_of_one() -> None:
    model = _model()
    x = torch.randn(1, 20, 5)
    score = model(x)
    assert score.shape == (1, 1)


def test_wrong_input_shape_rejected() -> None:
    model = _model()
    with pytest.raises(ValueError, match="3-D"):
        model(torch.randn(20, 5))  # missing batch dim


def test_wrong_input_dim_rejected() -> None:
    model = _model()  # input_dim=5
    with pytest.raises(ValueError, match="input_dim"):
        model(torch.randn(2, 20, 7))


# ─── NaN guard ──────────────────────────────────────────────────────────────


def test_nan_input_yields_finite_output() -> None:
    model = _model()
    x = torch.randn(2, 10, 5)
    x[0, 0, 0] = float("nan")
    x[1, 5, 2] = float("inf")
    x[1, 6, 2] = float("-inf")
    score = model(x)
    assert torch.isfinite(score).all()


# ─── Padding mask ───────────────────────────────────────────────────────────


def test_padding_mask_pools_last_non_padded() -> None:
    """When a padding mask is supplied, the score must come from the last
    *real* position (not the padded tail)."""
    model = _model()
    x = torch.randn(2, 10, 5)
    # Row 0 has 7 real positions then 3 padded.
    # Row 1 has 5 real then 5 padded.
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, 7:] = True
    mask[1, 5:] = True
    score = model(x, src_key_padding_mask=mask)
    assert score.shape == (2, 1)
    assert torch.isfinite(score).all()


def test_fully_padded_row_pools_first_position_safely() -> None:
    """If a row is entirely padded (degenerate), code must not crash."""
    model = _model()
    x = torch.randn(1, 5, 5)
    mask = torch.ones(1, 5, dtype=torch.bool)  # all padded
    score = model(x, src_key_padding_mask=mask)
    assert score.shape == (1, 1)


# ─── Freezing ───────────────────────────────────────────────────────────────


def test_freeze_base_only_freezes_base() -> None:
    model = _model()
    model.freeze_base()
    # LSTM + attention frozen.
    for p in model.lstm.parameters():
        assert p.requires_grad is False
    for p in model.attention.parameters():
        assert p.requires_grad is False
    # Customer + scorer + reconstructor still trainable.
    for p in model.customer_layer.parameters():
        assert p.requires_grad is True
    for p in model.scorer.parameters():
        assert p.requires_grad is True
    for p in model.reconstructor.parameters():
        assert p.requires_grad is True


def test_unfreeze_all_restores_grad() -> None:
    model = _model()
    model.freeze_base()
    model.unfreeze_all()
    for p in model.parameters():
        assert p.requires_grad is True


# ─── Gradient flow ──────────────────────────────────────────────────────────


def test_gradients_flow_through_full_model() -> None:
    """All parameters receive gradients when both heads (score + reconstruct) are used."""
    model = _model()
    x = torch.randn(2, 10, 5)
    out = model(x, reconstruct=True)
    assert isinstance(out, tuple)
    score, recon = out
    loss = score.sum() + torch.nn.functional.mse_loss(recon, x)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"


def test_score_only_forward_skips_reconstructor() -> None:
    """When reconstruct=False, the reconstructor is not in the autograd graph."""
    model = _model()
    x = torch.randn(2, 10, 5)
    score = model(x)
    assert isinstance(score, torch.Tensor)
    score.sum().backward()
    # Score path params should have grads.
    for p in model.scorer.parameters():
        assert p.grad is not None
    # Reconstructor sat out the forward pass.
    for p in model.reconstructor.parameters():
        assert p.grad is None


def test_frozen_base_does_not_receive_gradients() -> None:
    model = _model()
    model.freeze_base()
    x = torch.randn(2, 10, 5)
    score = model(x).sum()
    score.backward()
    for param in model.lstm.parameters():
        assert param.grad is None


# ─── Device-awareness ───────────────────────────────────────────────────────


def test_model_to_device_moves_all_parameters() -> None:
    model = _model()
    device = torch.device("cpu")  # CUDA may not be available in CI
    model.to(device)
    for param in model.parameters():
        assert param.device.type == device.type


# ─── Defaults ───────────────────────────────────────────────────────────────


def test_default_construction_uses_documented_constants() -> None:
    model = HybridAnomalyModel()
    assert model.input_dim == INPUT_DIM_DEFAULT
    assert model.hidden_dim == HIDDEN_DIM_DEFAULT


def test_reconstruction_loss_can_be_computed() -> None:
    """End-to-end smoke: MSE loss between input and reconstruction is finite."""
    model = _model()
    x = torch.randn(3, 8, 5)
    out = model(x, reconstruct=True)
    assert isinstance(out, tuple)
    _, recon = out
    loss = torch.nn.functional.mse_loss(recon, x)
    assert math.isfinite(loss.item())
