"""Uncertainty computation for Q-Triage routing."""

import math
import numpy as np


def compute_uncertainty(probs):
"""Return 1 - 2 * abs(p - 0.5) for probabilities in [0.0, 1.0]."""
if isinstance(probs, (int, float)) and not isinstance(probs, bool):
    p = float(probs)
    if math.isnan(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"prob must be in [0.0, 1.0] and not NaN, got {probs!r}")
    return float(1.0 - 2.0 * abs(p - 0.5))

arr = np.asarray(probs, dtype=float)
if arr.ndim != 1:
    raise ValueError("probs must be a 1D array-like sequence")
if len(arr) > 0 and (
    np.any(~np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0))
):
    raise ValueError("probs must contain finite values within [0.0, 1.0]")
return 1.0 - 2.0 * np.abs(arr - 0.5)
