import sys
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.data.loader import load_dataset
from src.data.preprocessing import (
    SCALE_COLS,
    fit_scaler,
    load_scaler,
    save_scaler,
    split_dataset,
    transform_with_scaler,
)
from src.classical.calibration import select_best_calibrator
from src.classical.xgboost_model import (
    fit_sigmoid_calibrator,
    predict_raw_proba,
    save_booster,
    save_calibrator,
    train_stage1_booster,
)
from src.routing.adaptive_router import (
    DEFAULT_CAPACITY,
    fit_single_tx_threshold,
    route_batch,
    save_router_config,
)
from src.quantum.feature_selection import extract_selected_features, select_top_features
from src.quantum.correlation_graph import (
    filter_fraud_training_rows,
    fraud_correlation_matrix,
    plot_correlation_graph,
    select_cnot_pairs,
)
from src.quantum.hqnn import train_all_hqnn_variants


def _stratified_val_mask(y: pd.Series, val_fraction: float = 0.20, random_state: int = 42) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    y_arr = y.to_numpy()
    val_mask = np.zeros(len(y_arr), dtype=bool)
    for cls in sorted(np.unique(y_arr)):
        cls_pos = np.flatnonzero(y_arr == cls)
        n_val = int(round(val_fraction * len(cls_pos)))
        chosen = rng.choice(cls_pos, size=n_val, replace=False)
        val_mask[chosen] = True
    return val_mask


def generate_oof_predictions(
    df: pd.DataFrame,
    dev_idx: np.ndarray,
    n_splits: int = 5,
    num_boost_round: int = 350,
    capacity: float = DEFAULT_CAPACITY,
    random_state: int = 42,
) -> tuple[pd.DataFrame, float]:
    dev_df = df.loc[dev_idx].copy()
    y_all = dev_df["Class"].to_numpy(dtype=int)
    folds = np.zeros(len(dev_df), dtype=int)
    rng = np.random.default_rng(random_state)
    for cls in sorted(np.unique(y_all)):
        pos = np.flatnonzero(y_all == cls)
        rng.shuffle(pos)
        folds[pos] = np.arange(len(pos)) % n_splits

    oof_raw = np.zeros(len(dev_df), dtype=float)
    oof_cal = np.zeros(len(dev_df), dtype=float)

    for fold in range(n_splits):
        va_mask = folds == fold
        tr_mask = ~va_mask

        tr_sub = dev_df.iloc[tr_mask].copy()
        va_sub = dev_df.iloc[va_mask].copy()

        scaler_params = fit_scaler(tr_sub, cols=SCALE_COLS)
        tr_scaled = transform_with_scaler(tr_sub, scaler_params)
        va_scaled = transform_with_scaler(va_sub, scaler_params)

        X_tr, y_tr = tr_scaled.drop(columns=["Class"]), tr_scaled["Class"].to_numpy(dtype=float)
        X_va, y_va = va_scaled.drop(columns=["Class"]), va_scaled["Class"].to_numpy(dtype=float)

        inner_val_mask = _stratified_val_mask(pd.Series(y_tr), val_fraction=0.20, random_state=random_state + fold)
        X_fit, y_fit = X_tr.loc[~inner_val_mask], y_tr[~inner_val_mask]
        X_cal, y_cal = X_tr.loc[inner_val_mask], y_tr[inner_val_mask]

        booster = train_stage1_booster(
            X_fit,
            y_fit,
            X_cal,
            y_cal,
            num_boost_round=num_boost_round,
            early_stopping_rounds=25,
            random_state=random_state + fold,
        )
        cal_raw = predict_raw_proba(booster, X_cal)
        sig_cal = fit_sigmoid_calibrator(cal_raw, y_cal)
        calibrator, _ = select_best_calibrator(cal_raw, y_cal, sig_cal)

        va_raw = predict_raw_proba(booster, X_va)
        from src.classical.xgboost_model import apply_calibrator
        va_cal = apply_calibrator(va_raw, calibrator)

        oof_raw[va_mask] = va_raw
        oof_cal[va_mask] = va_cal

    threshold = fit_single_tx_threshold(oof_cal, capacity=capacity)
    oof_df = pd.DataFrame(
        {
            "row_index": dev_idx,
            "fold": folds,
            "Class": y_all,
            "stage1_raw_prob": oof_raw,
            "stage1_oof_prob": oof_cal,
        }
    )
    return oof_df, threshold


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage-1 fraud detection and adaptive router.")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Training mode: 'quick' for fast verification, 'full' for full boosting rounds.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    num_boost_round = 150 if args.mode == "quick" else 600
    oof_rounds = 120 if args.mode == "quick" else 350

    df = load_dataset()
    X_dev, _X_test, y_dev, _y_test = split_dataset(df, test_size=0.20, random_state=42)
    dev_idx = X_dev.index.to_numpy()

    val_mask = _stratified_val_mask(y_dev, val_fraction=0.20, random_state=42)
    dev_full = df.loc[dev_idx]
    tr_raw = dev_full.loc[~val_mask]
    va_raw = dev_full.loc[val_mask]

    scaler_params = fit_scaler(tr_raw, cols=SCALE_COLS)
    save_scaler(scaler_params)
    loaded_scaler = load_scaler()

    tr_scaled = transform_with_scaler(tr_raw, loaded_scaler)
    va_scaled = transform_with_scaler(va_raw, loaded_scaler)

    booster = train_stage1_booster(
        tr_scaled.drop(columns=["Class"]),
        tr_scaled["Class"],
        va_scaled.drop(columns=["Class"]),
        va_scaled["Class"],
        num_boost_round=num_boost_round,
        random_state=42,
    )
    save_booster(booster)

    va_raw_probs = predict_raw_proba(booster, va_scaled.drop(columns=["Class"]))
    sig_calibrator = fit_sigmoid_calibrator(va_raw_probs, va_scaled["Class"])
    calibrator, cal_report = select_best_calibrator(va_raw_probs, va_scaled["Class"], sig_calibrator)
    save_calibrator(calibrator)

    oof_df, threshold = generate_oof_predictions(
        df,
        dev_idx,
        n_splits=5,
        num_boost_round=oof_rounds,
        capacity=DEFAULT_CAPACITY,
        random_state=42,
    )
    save_router_config(threshold=threshold, capacity=DEFAULT_CAPACITY)

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    oof_df.to_csv("artifacts/oof_stage1.csv", index=False)
    joblib.dump(oof_df, "artifacts/oof_stage1.joblib")

    # Stage 2/3: route only the most uncertain OOF development examples.
    routed_positions, routed_pct = route_batch(
        oof_df["stage1_oof_prob"].to_numpy(),
        capacity=DEFAULT_CAPACITY,
    )
    routed_oof = oof_df.iloc[routed_positions].copy()
    routed_fraud = int(routed_oof["Class"].sum())
    routed_legit = int(len(routed_oof) - routed_fraud)

    selected_features = select_top_features(
        booster,
        k=6,
        feature_names=list(tr_scaled.drop(columns=["Class"]).columns),
    )

    tr_fraud = filter_fraud_training_rows(
        tr_scaled.drop(columns=["Class"]),
        tr_scaled["Class"].to_numpy(),
        selected_features=selected_features,
    )
    correlation_matrix = fraud_correlation_matrix(tr_fraud)
    correlation_pairs = select_cnot_pairs(correlation_matrix, k=5)
    plot_correlation_graph(
        correlation_matrix,
        correlation_pairs,
        output_path=Path("artifacts/plots/fraud_correlation_graph.png"),
        is_synthetic=False,
    )

    print(
        f"Routed to quantum: {len(routed_oof)} examples "
        f"({routed_pct:.2f}% of OOF dev data) | "
        f"fraud={routed_fraud} | legitimate={routed_legit}"
    )
    print(
        f"Selected quantum features: {selected_features} | "
        f"Correlation CNOT pairs: {correlation_pairs}"
    )

    if len(routed_oof) > 0:
        dev_scaled = transform_with_scaler(dev_full, loaded_scaler)
        routed_rows = dev_scaled.loc[routed_oof["row_index"].to_numpy()]
        routed_X = extract_selected_features(routed_rows, selected_features).to_numpy(dtype=np.float32)
        routed_y = routed_oof["Class"].to_numpy(dtype=np.int64)

        rng = np.random.default_rng(42)
        val_positions = []
        train_positions = []
        for cls in (0, 1):
            cls_positions = np.flatnonzero(routed_y == cls)
            if len(cls_positions) == 0:
                continue
            rng.shuffle(cls_positions)
            n_val = max(1, int(round(0.20 * len(cls_positions)))) if len(cls_positions) > 1 else 0
            val_positions.extend(cls_positions[:n_val].tolist())
            train_positions.extend(cls_positions[n_val:].tolist())

        if (
            len(train_positions) > 0
            and len(val_positions) > 0
            and len(set(routed_y[val_positions].tolist())) == 2
            and len(set(routed_y[train_positions].tolist())) == 2
        ):
            tr_pos = np.asarray(train_positions, dtype=int)
            va_pos = np.asarray(val_positions, dtype=int)
            train_all_hqnn_variants(
                X_train=routed_X[tr_pos],
                y_train=routed_y[tr_pos],
                X_val=routed_X[va_pos],
                y_val=routed_y[va_pos],
                correlation_pairs=correlation_pairs,
                selected_features=selected_features,
                mode=args.mode,
                seed=42,
                artifacts_dir=Path("artifacts/models"),
                save_artifacts=True,
                verbose=False,
            )
        elif routed_fraud < 5:
            print(
                "Quantum training warning: too few routed fraud examples "
                f"(fraud={routed_fraud}, legitimate={routed_legit}); "
                "training was skipped because routed validation/training splits "
                "could not contain both classes."
            )
        else:
            print(
                "Quantum training warning: routed examples could not produce "
                "training and validation splits containing both classes; "
                f"routed fraud={routed_fraud}, legitimate={routed_legit}. Training skipped."
            )

    print(
        f"Mode: {args.mode} | Calibrator: {cal_report['winner']} "
        f"(sigmoid Brier={cal_report['sigmoid_brier']:.6f}, isotonic Brier={cal_report['isotonic_brier']:.6f}) | "
        f"OOF rows: {len(oof_df)} | Mean OOF prob: {oof_df['stage1_oof_prob'].mean():.6f} | "
        f"Router threshold: {threshold:.6f}"
    )


if __name__ == "__main__":
    main()

