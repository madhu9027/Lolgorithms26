import math
from pathlib import Path
import joblib
import numpy as np
from src.routing.uncertainty import compute_uncertainty

DEFAULT_CAPACITY = 0.03
MIN_CAPACITY = 0.02
MAX_CAPACITY = 0.05


def validate_capacity(capacity: float) -> float:
    cap = float(capacity)
    if not np.isfinite(cap) or not (MIN_CAPACITY <= cap <= MAX_CAPACITY):
        raise ValueError(
            f"capacity must be between {MIN_CAPACITY:.2f} and {MAX_CAPACITY:.2f}, got {capacity}"
        )
    return cap


def route_batch(probs, capacity: float = DEFAULT_CAPACITY):
    cap = validate_capacity(capacity)
    u = compute_uncertainty(probs)
    n = len(u)
    if n == 0:
        return [], 0.0
    k = min(n, max(1, math.ceil(cap * n)))
    order = sorted(range(n), key=lambda idx: (-float(u[idx]), idx))
    routed_indices = sorted(order[:k])
    actual_pct = (k / n) * 100.0
    return routed_indices, actual_pct


def fit_single_tx_threshold(val_probs, capacity: float = DEFAULT_CAPACITY) -> float:
    cap = validate_capacity(capacity)
    u_val = compute_uncertainty(val_probs)
    if len(u_val) == 0:
        raise ValueError("val_probs must be non-empty")
    return float(np.quantile(u_val, 1.0 - cap))


def save_router_config(
    threshold: float,
    capacity: float = DEFAULT_CAPACITY,
    path: str = "artifacts/models/router_config.joblib",
) -> Path:
    cap = validate_capacity(capacity)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "default_capacity": cap,
            "min_capacity": MIN_CAPACITY,
            "max_capacity": MAX_CAPACITY,
            "single_tx_threshold": float(threshold),
        },
        out,
    )
    return out


def load_router_config(path: str = "artifacts/models/router_config.joblib") -> dict:
    return joblib.load(path)


def route_single_transaction(prob: float, threshold: float) -> dict:
    arr = compute_uncertainty([prob])
    u = float(arr[0])
    thresh = float(threshold)
    routed = bool(u >= thresh)
    reason = (
        "above fitted uncertainty threshold"
        if routed
        else "below fitted uncertainty threshold"
    )
    return {
        "routed": routed,
        "uncertainty": u,
        "threshold": thresh,
        "reason": reason,
    }


def predict_batch(probs, capacity: float = DEFAULT_CAPACITY) -> dict:
    cap = validate_capacity(capacity)
    u = compute_uncertainty(probs)
    n = len(u)
    routed_indices, actual_pct = route_batch(probs, capacity=cap)
    routed_set = set(routed_indices)
    cap_pct_label = f"{cap * 100:.0f}%" if (cap * 100).is_integer() else f"{cap * 100:.2f}%"
    reasons = [
        f"top {cap_pct_label} uncertainty in batch" if i in routed_set else f"outside top {cap_pct_label} uncertainty in batch"
        for i in range(n)
    ]
    return {
        "routed_indices": routed_indices,
        "routed_mask": [i in routed_set for i in range(n)],
        "uncertainties": u.tolist(),
        "reasons": reasons,
        "routed_count": len(routed_indices),
        "total_count": n,
        "actual_pct": actual_pct,
        "capacity": cap,
    }
