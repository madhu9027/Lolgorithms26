import unittest
import numpy as np
from src.classical.calibration import (
    compute_brier_score,
    compute_calibration_curve,
    fit_isotonic_calibrator,
    select_best_calibrator,
)
from src.classical.xgboost_model import (
    apply_calibrator,
    compute_scale_pos_weight,
    fit_sigmoid_calibrator,
    predict_raw_proba,
    train_stage1_booster,
)


class TestClassicalAndCalibration(unittest.TestCase):
    def test_scale_pos_weight(self):
        y = np.array([0, 0, 0, 0, 1])
        self.assertAlmostEqual(compute_scale_pos_weight(y), 4.0)

    def test_train_predict_and_calibration_comparison(self):
        rng = np.random.default_rng(7)
        X_tr = rng.normal(size=(120, 6))
        y_tr = (X_tr[:, 0] + rng.normal(scale=0.5, size=120) > 1.2).astype(int)
        X_va = rng.normal(size=(60, 6))
        y_va = (X_va[:, 0] + rng.normal(scale=0.5, size=60) > 1.2).astype(int)

        booster = train_stage1_booster(X_tr, y_tr, X_va, y_va, num_boost_round=15, early_stopping_rounds=5)
        raw_va = predict_raw_proba(booster, X_va)
        self.assertEqual(raw_va.shape, (60,))

        sig = fit_sigmoid_calibrator(raw_va, y_va)
        winner, report = select_best_calibrator(raw_va, y_va, sig, n_bins=5)
        self.assertIn(report["winner"], {"sigmoid", "isotonic"})
        self.assertGreaterEqual(report["sigmoid_brier"], 0.0)
        self.assertGreaterEqual(report["isotonic_brier"], 0.0)
        self.assertIsInstance(compute_calibration_curve(y_va, apply_calibrator(raw_va, winner), n_bins=5), list)

        iso = fit_isotonic_calibrator(raw_va, y_va)
        iso_probs = apply_calibrator(raw_va, iso)
        self.assertTrue(np.all((iso_probs >= 0.0) & (iso_probs <= 1.0)))
        self.assertGreaterEqual(compute_brier_score(y_va, iso_probs), 0.0)


if __name__ == "__main__":
    unittest.main()
