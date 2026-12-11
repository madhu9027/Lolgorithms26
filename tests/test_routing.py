"""Standalone unit tests for Q-Triage uncertainty and quantum simulation routing."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.routing.adaptive_router import route_batch
from src.routing.uncertainty import compute_uncertainty


def test_uncertainty_bounds_and_peak() -> None:
    """Verify margin-based uncertainty peaks at 0.5 and stays clamped in [0.0, 1.0]."""
    assert compute_uncertainty(0.5) == 1.0
    assert compute_uncertainty(0.0) == 0.0
    assert compute_uncertainty(1.0) == 0.0
    assert abs(compute_uncertainty(0.25) - 0.5) < 1e-12
    assert abs(compute_uncertainty(0.75) - 0.5) < 1e-12
    assert compute_uncertainty(-0.5) == 0.0
    assert compute_uncertainty(1.5) == 0.0
    assert isinstance(compute_uncertainty(0.4), float)


def test_route_batch_capacity_and_thresholds() -> None:
    """Verify capacity-constrained quantum simulation routing and tie-breaking."""
    probs = [0.05, 0.48, 0.92, 0.50, 0.30]
    routed = route_batch(probs, capacity=0.40)
    # int(5 * 0.40) == 2 -> highest uncertainties are index 3 (0.50 -> 1.0) and index 1 (0.48 -> 0.96).
    assert routed == [False, True, False, True, False]

    # Tie-breaking preserves original index order when uncertainties are equal.
    tied = route_batch([0.2, 0.8, 0.5, 0.5], capacity=0.50)
    assert tied == [False, False, True, True]

    tied_single = route_batch([0.5, 0.5, 0.5], capacity=0.34)
    assert tied_single == [True, False, False]

    # Non-positive capacity disables quantum simulation routing.
    assert route_batch(probs, capacity=0.0) == [False, False, False, False, False]
    assert route_batch(probs, capacity=-0.1) == [False, False, False, False, False]

    # Capacity >= 1.0 routes the entire batch to quantum simulation.
    assert route_batch(probs, capacity=1.5) == [True, True, True, True, True]


def test_route_batch_empty_and_clamping() -> None:
    """Verify empty batch handling and probability clamping during routing."""
    assert route_batch([], capacity=0.03) == []
    assert route_batch([], capacity=0.0) == []

    # Single-element batch with positive capacity routes at least k=1 item to quantum simulation.
    assert route_batch([0.1], capacity=0.03) == [True]

    # Out-of-range probabilities clamp to 0.0 / 1.0 (uncertainty 0.0), behind uncertain center items.
    routed_clamped = route_batch([-0.5, 0.45, 1.5], capacity=0.34)
    assert routed_clamped == [False, True, False]


def run_all_tests() -> None:
    """Execute all routing tests without requiring pytest."""
    test_uncertainty_bounds_and_peak()
    test_route_batch_capacity_and_thresholds()
    test_route_batch_empty_and_clamping()
    print("ALL_ROUTING_TESTS_OK")


if __name__ == "__main__":
    run_all_tests()
