from pathlib import Path
import joblib
import numpy as np
import pandas as pd

SCALE_COLS = ['Time', 'Amount']


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    save_path: str = 'artifacts/splits/split_indices.joblib',
):
    if 'Class' not in df.columns:
        raise ValueError("Expected 'Class' column in DataFrame")
    rng = np.random.default_rng(random_state)
    test_parts = []
    for cls in sorted(df['Class'].unique()):
        cls_idx = df.index[df['Class'] == cls].to_numpy()
        n_test = int(round(test_size * len(cls_idx)))
        chosen = rng.choice(cls_idx, size=n_test, replace=False)
        test_parts.append(chosen)
    test_idx = np.sort(np.concatenate(test_parts))
    train_idx = df.index.difference(test_idx).to_numpy()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'train_idx': train_idx, 'test_idx': test_idx}, out)
    X_dev = df.loc[train_idx].drop(columns=['Class'])
    y_dev = df.loc[train_idx, 'Class']
    X_test = df.loc[test_idx].drop(columns=['Class'])
    y_test = df.loc[test_idx, 'Class']
    return X_dev, X_test, y_dev, y_test


def fit_scaler(df_train: pd.DataFrame, cols=SCALE_COLS) -> dict:
    med = df_train[list(cols)].median()
    q75 = df_train[list(cols)].quantile(0.75)
    q25 = df_train[list(cols)].quantile(0.25)
    iqr = (q75 - q25).replace(0.0, 1.0)
    return {'cols': list(cols), 'median': med.to_dict(), 'iqr': iqr.to_dict()}


def transform_with_scaler(df: pd.DataFrame, scaler_params: dict) -> pd.DataFrame:
    out = df.copy()
    cols = scaler_params['cols']
    med = pd.Series(scaler_params['median'], dtype=float)
    iqr = pd.Series(scaler_params['iqr'], dtype=float)
    out[cols] = (out[cols].astype(float) - med) / iqr
    return out


def save_scaler(scaler_params: dict, save_path: str = 'artifacts/models/scaler_params.joblib') -> Path:
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler_params, out)
    return out


def load_scaler(load_path: str = 'artifacts/models/scaler_params.joblib') -> dict:
    return joblib.load(load_path)
