<<<<<<< HEAD
"""Adaptive capacity-constrained routing for Q-Triage quantum simulation.

Minimum-one rule:
When the batch is non-empty (n > 0) and capacity > 0, at least one transaction
is routed: k = max(1, min(n, int(n * capacity))). When n == 0 or capacity == 0,
zero transactions are routed.
"""

from collections.abc import Sequence
import math

from src.routing.uncertainty import compute_uncertainty


def _validate_capacity(capacity: float) -> float:
    """Validate that capacity is not NaN and lies within [0.0, 1.0]."""
    cap = float(capacity)
    if math.isnan(cap) or not (0.0 <= cap <= 1.0):
        raise ValueError(
            f"capacity must be in [0.0, 1.0] and not NaN, got {capacity!r}"
=======
﻿import math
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
>>>>>>> origin/main
        )
    return cap


<<<<<<< HEAD
def _evaluate_batch(
    probs: Sequence[float],
    capacity: float,
    transaction_ids: Sequence[str] | None = None,
) -> list[tuple[bool, str]]:
    """Compute per-transaction routing decisions and quantum simulation explanations."""
    cap = _validate_capacity(capacity)
    n = len(probs)

    if transaction_ids is not None and len(transaction_ids) != n:
        raise ValueError(
            f"transaction_ids length ({len(transaction_ids)}) must match probs length ({n})"
        )

    uncertainties = [compute_uncertainty(p) for p in probs]

    if n == 0:
        return []

    if cap == 0.0:
        return [
            (False, "not routed to quantum simulation: capacity is 0.0")
            for _ in range(n)
        ]

    # Minimum-one rule: any positive capacity on a non-empty batch routes at least 1 item.
    raw_count = int(n * cap)
    k = max(1, min(n, raw_count))

    ranked_indices = sorted(
        range(n),
        key=lambda idx: (
            -round(uncertainties[idx], 12),
            str(transaction_ids[idx]) if transaction_ids is not None else idx,
            idx,
        ),
    )
    selected = set(ranked_indices[:k])
    rank_by_index = {idx: rank + 1 for rank, idx in enumerate(ranked_indices)}

    decisions: list[tuple[bool, str]] = []
    for idx in range(n):
        unc = uncertainties[idx]
        rank = rank_by_index[idx]
        if idx in selected:
            if raw_count == 0:
                reason = (
                    f"routed to quantum simulation (rank {rank}/{n}, "
                    f"uncertainty={unc:.4f}, minimum-one rule at capacity={cap:.4f})"
                )
            else:
                reason = (
                    f"routed to quantum simulation (rank {rank}/{n}, "
                    f"uncertainty={unc:.4f}, top {k} within capacity={cap:.4f})"
                )
            decisions.append((True, reason))
        else:
            reason = (
                f"not routed to quantum simulation (rank {rank}/{n}, "
                f"uncertainty={unc:.4f}, outside top {k} for capacity={cap:.4f})"
            )
            decisions.append((False, reason))

    return decisions


def route_batch(
    probs: Sequence[float],
    capacity: float,
    transaction_ids: Sequence[str] | None = None,
) -> list[bool]:
    """Route top-uncertainty transactions to quantum simulation within capacity [0, 1]."""
    return [routed for routed, _ in _evaluate_batch(probs, capacity, transaction_ids)]


def route_batch_with_reasons(
    probs: Sequence[float],
    capacity: float,
    transaction_ids: Sequence[str] | None = None,
) -> list[tuple[bool, str]]:
    """Return (routed, reason) tuples for each transaction in the batch."""
    return _evaluate_batch(probs, capacity, transaction_ids)


def actual_routed_percentage(routed: Sequence[bool]) -> float:
    """Return the actual percentage (0.0 to 100.0) of transactions routed."""
    if not routed:
        return 0.0
    return float((sum(1 for flag in routed if flag) / len(routed)) * 100.0)
=======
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
>>>>>>> origin/main
