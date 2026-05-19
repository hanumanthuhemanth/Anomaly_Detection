"""Pytest configuration shared across the shared/ test suite."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _deterministic_seeds() -> None:
    """Seed Python, NumPy, and torch RNGs for every test to ensure reproducibility."""
    import random

    import numpy as np
    import torch

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
