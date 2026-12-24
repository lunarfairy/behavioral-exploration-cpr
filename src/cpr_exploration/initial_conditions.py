"""Shared initial-condition sampling aligned with cpr-updown conventions."""
from __future__ import annotations

import numpy as np


def generate_shared_initial_conditions(
    n_initial: int = 50,
    seed: int = 261242,
    lower: float = 0.0,
    upper: float = 1.0,
) -> np.ndarray:
    """Sample n_initial pairs (R0, x0) independently from Uniform(lower, upper)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(lower, upper, size=(n_initial, 2))
