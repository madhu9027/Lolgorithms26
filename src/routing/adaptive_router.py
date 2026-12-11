"""Adaptive capacity-constrained routing for Q-Triage quantum simulation."""

from src.routing.uncertainty import compute_uncertainty


def route_batch(probs: list[float], capacity: float) -> list[bool]:
    """Route the top-uncertainty fraction of a batch up to the given capacity."""
    if not probs or capacity <= 0:
        return [False for _ in probs]

    k = max(1, min(len(probs), int(len(probs) * capacity)))
    uncertainties = [compute_uncertainty(p) for p in probs]
    ranked_indices = sorted(
        range(len(probs)),
        key=lambda idx: (-uncertainties[idx], idx),
    )

    routed = [False for _ in probs]
    for idx in ranked_indices[:k]:
        routed[idx] = True
    return routed
