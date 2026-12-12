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
        )
    return cap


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
