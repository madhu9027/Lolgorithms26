
from pathlib import Path

import pandas as pd

# Find the main project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Location of the credit card dataset
DATASET_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

def load_dataset():
    """Load and validate the credit card fraud dataset."""

    # Check whether the dataset exists
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}\n"
            "Please download creditcard.csv and place it inside "
            "the project's data folder."
        )

    # Read the CSV file
    df = pd.read_csv(DATASET_PATH)

    # Expected dataset columns
    expected_columns = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", "Class"]
    )

    # Check for missing columns
    missing_columns = [
        col for col in expected_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing these columns: {missing_columns}"
        )

    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")


    # Check for missing values
    missing_values = df.isnull().sum().sum()
    print(f"Missing values: {missing_values}")

    # Check for duplicate transactions
    duplicate_count = df.duplicated().sum()
    print(f"Duplicate rows: {duplicate_count}")

    # Validate Class column
    valid_classes = {0, 1}
    actual_classes = set(df["Class"].unique())

    if not actual_classes.issubset(valid_classes):
        raise ValueError(
            f"Invalid Class values found: {actual_classes - valid_classes}"
        )

    # Count genuine and fraudulent transactions
    class_counts = df["Class"].value_counts().sort_index()

    print("\nTransaction counts:")
    print(f"Genuine transactions (0): {class_counts.get(0, 0)}")
    print(f"Fraudulent transactions (1): {class_counts.get(1, 0)}")

    # Calculate fraud percentage
    fraud_percentage = (df["Class"].sum() / len(df)) * 100

    print(f"Fraud percentage: {fraud_percentage:.3f}%")

    return df