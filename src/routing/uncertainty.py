"""Uncertainty computation for Q-Triage quantum simulation routing."""

from collections.abc import Sequence
import math

import numpy as np


def compute_uncertainty(
    prob_or_probs: float | Sequence[float] | np.ndarray,
) -> float | np.ndarray:
    """Return 1 - 2 * abs(p - 0.5) for a scalar or 1D array-like in [0.0, 1.0].

    Raises ValueError if any value is NaN/inf, outside [0.0, 1.0], or not 1D.
    """
    if np.ndim(prob_or_probs) == 0:
        p = float(prob_or_probs)
        if math.isnan(p) or not (0.0 <= p <= 1.0):
            raise ValueError(
                f"prob must be in [0.0, 1.0] and not NaN, got {prob_or_probs!r}"
            )
        return float(1.0 - 2.0 * abs(p - 0.5))

    arr = np.asarray(prob_or_probs, dtype=float)
    if arr.ndim != 1:
        raise ValueError("probs must be a scalar or 1D array-like sequence")
    if len(arr) > 0 and (
        np.any(~np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0))
    ):
        raise ValueError("probs must contain finite values within [0.0, 1.0]")
    return 1.0 - 2.0 * np.abs(arr - 0.5)
