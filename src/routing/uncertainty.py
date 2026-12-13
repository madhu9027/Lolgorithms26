<<<<<<< HEAD
"""Uncertainty computation for Q-Triage routing."""

import math


def compute_uncertainty(prob: float) -> float:
    """Return 1 - 2 * abs(prob - 0.5) for prob in [0.0, 1.0].

    Raises ValueError if prob is NaN or outside [0.0, 1.0].
    """
    p = float(prob)
    if math.isnan(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"prob must be in [0.0, 1.0] and not NaN, got {prob!r}")
    return float(1.0 - 2.0 * abs(p - 0.5))
=======
﻿import numpy as np


def compute_uncertainty(probs) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1:
        raise ValueError("probs must be a 1D array-like sequence")
    if len(arr) > 0 and (
        np.any(~np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0))
    ):
        raise ValueError("probs must contain finite values within [0.0, 1.0]")
    return 1.0 - 2.0 * np.abs(arr - 0.5)
>>>>>>> origin/main
