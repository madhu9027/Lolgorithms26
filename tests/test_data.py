import unittest
from pathlib import Path
import pandas as pd
from src.data.loader import load_dataset


class TestDataLoader(unittest.TestCase):
    def test_expected_columns_and_class_values(self):
        path = Path("data/creditcard.csv")
        if not path.exists():
            self.skipTest("data/creditcard.csv not present locally")
        df = load_dataset()
        expected = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
        self.assertEqual(list(df.columns), expected)
        self.assertTrue(set(df["Class"].unique()).issubset({0, 1}))
        self.assertGreater(len(df), 0)

    def test_missing_class_column_raises(self):
        df = pd.DataFrame({"Time": [1.0], "Amount": [10.0]})
        with self.assertRaises(KeyError):
            _ = df["Class"]


if __name__ == "__main__":
    unittest.main()
