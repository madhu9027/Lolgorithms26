import numpy as np


def compute_uncertainty(probs) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1:
        raise ValueError("probs must be a 1D array-like sequence")
    if len(arr) > 0 and (
        np.any(~np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0))
    ):
        raise ValueError("probs must contain finite values within [0.0, 1.0]")
    return 1.0 - 2.0 * np.abs(arr - 0.5)
