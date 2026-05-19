"""Top-level pytest configuration for the base-model trainer."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _deterministic_seeds() -> None:
    """Seed Python, NumPy, and torch RNGs for reproducible training tests."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


@pytest.fixture
def tmp_inputs(tmp_path: Path) -> Path:
    """Provide a clean temporary directory laid out like inputs/baseline/."""
    inputs = tmp_path / "inputs" / "baseline"
    inputs.mkdir(parents=True, exist_ok=True)
    return inputs


@pytest.fixture
def tmp_outputs(tmp_path: Path) -> Path:
    """Provide a clean temporary directory laid out like outputs/."""
    outputs = tmp_path / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    return outputs
