<<<<<<< HEAD
"""Unit tests for Q-Triage uncertainty and quantum simulation routing."""

import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.routing.adaptive_router import (
    actual_routed_percentage,
    route_batch,
    route_batch_with_reasons,
=======
﻿import unittest
import numpy as np
from src.routing.adaptive_router import (
    fit_single_tx_threshold,
    predict_batch,
    route_batch,
    route_single_transaction,
>>>>>>> origin/main
)
from src.routing.uncertainty import compute_uncertainty


<<<<<<< HEAD
def _assert_raises_value_error(fn, *args, **kwargs) -> None:
    """Assert that calling fn raises ValueError."""
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn.__name__}{args!r}")


def test_uncertainty_bounds_and_peak() -> None:
    """Verify margin-based uncertainty peaks at 0.5 and equals 0.0 at 0.0 and 1.0."""
    assert compute_uncertainty(0.5) == 1.0
    assert compute_uncertainty(0.0) == 0.0
    assert compute_uncertainty(1.0) == 0.0
    assert abs(compute_uncertainty(0.25) - 0.5) < 1e-12
    assert abs(compute_uncertainty(0.75) - 0.5) < 1e-12
    assert isinstance(compute_uncertainty(0.4), float)


def test_invalid_probability_raises_value_error() -> None:
    """Verify NaN and out-of-range probabilities raise ValueError without clamping."""
    for bad_prob in (math.nan, -0.1, 1.1, float("-inf"), float("inf")):
        _assert_raises_value_error(compute_uncertainty, bad_prob)
        _assert_raises_value_error(route_batch, [0.5, bad_prob], 0.5)
        _assert_raises_value_error(route_batch, [bad_prob], 0.0)
        _assert_raises_value_error(route_batch_with_reasons, [bad_prob], 0.5)


def test_invalid_capacity_raises_value_error() -> None:
    """Verify capacity outside [0, 1] or NaN raises ValueError."""
    for bad_capacity in (-0.1, 1.1, math.nan, float("-inf"), float("inf")):
        _assert_raises_value_error(route_batch, [0.5, 0.2], bad_capacity)
        _assert_raises_value_error(route_batch, [], bad_capacity)
        _assert_raises_value_error(route_batch_with_reasons, [0.5], bad_capacity)


def test_eight_transaction_example_at_three_percent() -> None:
    """Verify 8-transaction batch at 3% routes only 0.49 (12.5%) via minimum-one rule."""
    probs = [0.08, 0.49, 0.52, 0.91, 0.45, 0.15, 0.61, 0.38]
    routed = route_batch(probs, capacity=0.03)
    assert routed == [False, True, False, False, False, False, False, False]
    assert sum(routed) == 1
    assert actual_routed_percentage(routed) == 12.5


def test_tie_breaking_by_transaction_id_and_position() -> None:
    """Verify ties at 12-decimal uncertainty break by transaction ID or position."""
    # 0.49 and 0.51 have equal uncertainty (0.98) when rounded to 12 decimals.
    routed_by_id = route_batch(
        [0.49, 0.51],
        capacity=0.5,
        transaction_ids=["tx_z", "tx_a"],
    )
    assert routed_by_id == [False, True]

    # Without transaction_ids, ties break by original position.
    routed_by_pos = route_batch([0.49, 0.51], capacity=0.5)
    assert routed_by_pos == [True, False]

    # Equal probabilities break deterministically by lexicographical ID.
    routed_equal = route_batch(
        [0.5, 0.5, 0.5],
        capacity=0.34,
        transaction_ids=["tx_03", "tx_01", "tx_02"],
    )
    assert routed_equal == [False, True, False]

    _assert_raises_value_error(
        route_batch,
        [0.5, 0.5],
        0.5,
        transaction_ids=["only_one"],
    )


def test_route_batch_empty_zero_full_and_reasons() -> None:
    """Verify empty/0%/100% routing and presence of a reason per transaction."""
    assert route_batch([], capacity=0.03) == []
    assert route_batch([], capacity=0.0) == []
    assert actual_routed_percentage([]) == 0.0

    probs = [0.1, 0.5, 0.9]
    tx_ids = ["tx_1", "tx_2", "tx_3"]

    zero_decisions = route_batch_with_reasons(probs, capacity=0.0, transaction_ids=tx_ids)
    assert len(zero_decisions) == len(probs)
    assert [r for r, _ in zero_decisions] == [False, False, False]
    assert all(isinstance(reason, str) and reason.strip() for _, reason in zero_decisions)
    assert all("quantum simulation" in reason for _, reason in zero_decisions)

    partial_decisions = route_batch_with_reasons(probs, capacity=0.34, transaction_ids=tx_ids)
    assert len(partial_decisions) == len(probs)
    assert [r for r, _ in partial_decisions] == [False, True, False]
    assert all(isinstance(reason, str) and reason.strip() for _, reason in partial_decisions)
    assert all("quantum simulation" in reason for _, reason in partial_decisions)

    full_routed = route_batch(probs, capacity=1.0, transaction_ids=tx_ids)
    assert full_routed == [True, True, True]
    assert actual_routed_percentage(full_routed) == 100.0


def run_all_tests() -> None:
    """Execute all routing tests without requiring pytest."""
    test_uncertainty_bounds_and_peak()
    test_invalid_probability_raises_value_error()
    test_invalid_capacity_raises_value_error()
    test_eight_transaction_example_at_three_percent()
    test_tie_breaking_by_transaction_id_and_position()
    test_route_batch_empty_zero_full_and_reasons()
    print("ALL_ROUTING_TESTS_OK")


if __name__ == "__main__":
    run_all_tests()
=======
class TestRouting(unittest.TestCase):
    def test_higher_uncertainty_ranks_first(self):
        probs = [0.01, 0.50, 0.25, 0.99]
        u = compute_uncertainty(probs)
        self.assertAlmostEqual(u[1], 1.0)
        self.assertLess(u[0], u[2])
        self.assertLess(u[2], u[1])
        routed, _ = route_batch(probs, capacity=0.05)
        self.assertEqual(routed, [1])

    def test_capacity_and_actual_percentage(self):
        probs = np.linspace(0.01, 0.99, 100)
        routed, actual_pct = route_batch(probs, capacity=0.03)
        self.assertEqual(len(routed), 3)
        self.assertAlmostEqual(actual_pct, 3.0)
        res = predict_batch(probs, capacity=0.04)
        self.assertEqual(res["routed_count"], 4)
        self.assertAlmostEqual(res["actual_pct"], 4.0)
        self.assertEqual(len(res["reasons"]), 100)

    def test_small_batch_rounding(self):
        routed, actual_pct = route_batch([0.1, 0.5], capacity=0.02)
        self.assertEqual(len(routed), 1)
        self.assertAlmostEqual(actual_pct, 50.0)

    def test_ties_broken_by_index(self):
        # Two items with equal max uncertainty (0.5 vs 0.5)
        probs = [0.25, 0.75, 0.0]
        routed, _ = route_batch(probs, capacity=0.05)
        self.assertEqual(routed, [0])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            compute_uncertainty([0.5, np.nan])
        with self.assertRaises(ValueError):
            compute_uncertainty([-0.1, 0.5])
        with self.assertRaises(ValueError):
            compute_uncertainty([0.5, 1.2])
        with self.assertRaises(ValueError):
            route_batch([0.5, 0.4], capacity=0.10)

    def test_single_tx_threshold_and_reason(self):
        thresh = fit_single_tx_threshold([0.01, 0.5, 0.02, 0.98, 0.03], capacity=0.03)
        high = route_single_transaction(0.5, thresh)
        low = route_single_transaction(0.001, thresh)
        self.assertTrue(high["routed"])
        self.assertIn("reason", high)
        self.assertFalse(low["routed"])
        self.assertIn("reason", low)


if __name__ == "__main__":
    unittest.main()
>>>>>>> origin/main
