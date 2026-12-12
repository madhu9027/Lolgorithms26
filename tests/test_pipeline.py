import unittest
import numpy as np
import pandas as pd

from src.data.preprocessing import fit_scaler, split_dataset, transform_with_scaler
from src.classical.xgboost_model import apply_calibrator, compute_scale_pos_weight, fit_sigmoid_calibrator
from src.routing.uncertainty import compute_uncertainty
from src.routing.adaptive_router import fit_single_tx_threshold, route_batch, route_single_transaction


class TestFraudPipeline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        n = 100
        y = np.array([1] * 10 + [0] * 90)
        self.df = pd.DataFrame({
            "Time": rng.uniform(0, 1000, size=n),
            "Amount": rng.exponential(50.0, size=n),
            "V1": rng.normal(size=n),
            "Class": y,
        })

    def test_split_and_scaler_no_leakage(self):
        X_dev, X_test, y_dev, y_test = split_dataset(
            self.df, test_size=0.20, random_state=42, save_path="artifacts/splits/test_split_tmp.joblib"
        )
        self.assertEqual(len(X_dev) + len(X_test), len(self.df))
        self.assertEqual(len(set(X_dev.index).intersection(set(X_test.index))), 0)
        self.assertEqual(int(y_test.sum()), 2)

        dev_df = X_dev.copy()
        dev_df["Class"] = y_dev
        scaler = fit_scaler(dev_df, cols=["Time", "Amount"])
        scaled = transform_with_scaler(dev_df, scaler)
        self.assertAlmostEqual(float(scaled["Time"].median()), 0.0, places=6)

    def test_spw_and_sigmoid_calibrator(self):
        spw = compute_scale_pos_weight(np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(spw, 3.0)
        raw_p = np.linspace(0.05, 0.95, 50)
        y_true = (raw_p > 0.5).astype(float)
        cal = fit_sigmoid_calibrator(raw_p, y_true)
        out_p = apply_calibrator(raw_p, cal)
        self.assertTrue(np.all((out_p >= 0.0) & (out_p <= 1.0)))

    def test_uncertainty_and_routing(self):
        u = compute_uncertainty([0.0, 0.5, 1.0])
        np.testing.assert_allclose(u, [0.0, 1.0, 0.0])

        routed, pct = route_batch([0.1, 0.5, 0.49, 0.9, 0.01], capacity=0.03)
        self.assertEqual(routed, [1])
        self.assertAlmostEqual(pct, 20.0)

        thresh = fit_single_tx_threshold([0.01, 0.02, 0.48, 0.50, 0.99], capacity=0.03)
        high_res = route_single_transaction(0.50, thresh)
        low_res = route_single_transaction(0.001, thresh)
        self.assertTrue(high_res["routed"])
        self.assertFalse(low_res["routed"])

        with self.assertRaises(ValueError):
            route_batch([0.5], capacity=0.10)
        with self.assertRaises(ValueError):
            compute_uncertainty([1.2])


if __name__ == "__main__":
    unittest.main()
