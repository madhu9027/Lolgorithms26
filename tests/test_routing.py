import unittest
import numpy as np

from src.routing.adaptive_router import (
    fit_single_tx_threshold,
    predict_batch,
    route_batch,
    route_single_transaction,
)
from src.routing.uncertainty import compute_uncertainty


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
