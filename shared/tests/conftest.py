"""Pytest configuration shared across the shared/ test suite."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _deterministic_seeds() -> None:
    """Seed Python, NumPy, and torch RNGs for every test to ensure reproducibility."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
