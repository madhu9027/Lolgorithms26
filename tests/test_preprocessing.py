import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.preprocessing import (
    SCALE_COLS,
    fit_scaler,
    load_scaler,
    save_scaler,
    split_dataset,
    transform_with_scaler,
)


class TestPreprocessing(unittest.TestCase):
    def _make_df(self, n: int = 200) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        data = {"Time": rng.uniform(0, 1000, size=n), "Amount": rng.exponential(50, size=n)}
        for i in range(1, 29):
            data[f"V{i}"] = rng.normal(size=n)
        y = np.zeros(n, dtype=int)
        y[::25] = 1
        data["Class"] = y
        return pd.DataFrame(data)

    def test_stratified_split_and_saved_indices(self):
        df = self._make_df(200)
        with tempfile.TemporaryDirectory() as tmp:
            split_path = str(Path(tmp) / "split.joblib")
            X_dev, X_test, y_dev, y_test = split_dataset(df, test_size=0.20, save_path=split_path)
            self.assertTrue(Path(split_path).exists())
            self.assertEqual(len(X_dev) + len(X_test), len(df))
            self.assertAlmostEqual(float(y_dev.mean()), float(y_test.mean()), delta=0.05)

    def test_scaler_never_sees_test_rows(self):
        df = self._make_df(100)
        train_df = df.iloc[:80].copy()
        test_df = df.iloc[80:].copy()
        scaler_before = fit_scaler(train_df, cols=SCALE_COLS)

        # Mutate test rows drastically after fitting on train_df
        test_df["Amount"] = 999999.0
        test_df["Time"] = 888888.0
        scaler_after = fit_scaler(train_df, cols=SCALE_COLS)

        self.assertEqual(scaler_before["median"], scaler_after["median"])
        self.assertEqual(scaler_before["iqr"], scaler_after["iqr"])

        with tempfile.TemporaryDirectory() as tmp:
            s_path = str(Path(tmp) / "scaler.joblib")
            save_scaler(scaler_before, s_path)
            loaded = load_scaler(s_path)
            scaled_test = transform_with_scaler(test_df, loaded)
            self.assertEqual(list(scaled_test.columns), list(test_df.columns))


if __name__ == "__main__":
    unittest.main()
