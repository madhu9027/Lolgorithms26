import sys
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.preprocessing import StandardScaler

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
    load_booster,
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
from src.quantum.feature_selection import extract_selected_features, is_eligible_v_feature
from src.quantum.hqnn import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FULL_BATCH_SIZE,
    DEFAULT_SEED,
    fit_hqnn_calibrator,
    hqnn_predict,
    save_hqnn_calibrator,
    save_hqnn_weights,
    train_hqnn,
)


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


def _load_quantum_graph_config(
    path: str | Path = Path("artifacts/models/cnot_pairs.json"),
) -> tuple[list[str], list[tuple[int, int]]]:
    """Load and validate the shared feature and CNOT configuration artifact."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Quantum CNOT configuration not found: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    features = payload.get("features")
    pairs = payload.get("pairs")
    mapping = payload.get("qubit_mapping")
    if (
        not isinstance(features, list)
        or len(features) != 6
        or len(set(features)) != 6
        or not all(isinstance(name, str) and is_eligible_v_feature(name) for name in features)
    ):
        raise ValueError(f"{config_path} must define six distinct eligible V features.")
    if (
        not isinstance(mapping, dict)
        or not isinstance(pairs, list)
        or len(pairs) > 15
    ):
        raise ValueError(
            f"{config_path} must define a qubit mapping and at most 15 CNOT pairs."
        )

    for qubit, feature in enumerate(features):
        mapped = mapping.get(feature)
        if not isinstance(mapped, dict) or mapped.get("qubit") != qubit:
            raise ValueError(
                f"Invalid qubit mapping for feature {feature!r} in {config_path}."
            )

    cnot_pairs: list[tuple[int, int]] = []
    for item in pairs:
        try:
            control, target = int(item["control"]), int(item["target"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid CNOT pair entry in {config_path}: {item!r}") from exc
        if (
            control == target
            or not (0 <= control < len(features))
            or not (0 <= target < len(features))
        ):
            raise ValueError(f"Out-of-range CNOT pair {(control, target)} in {config_path}.")
        if (
            item.get("control_feature") != features[control]
            or item.get("target_feature") != features[target]
        ):
            raise ValueError(
                f"CNOT pair {(control, target)} disagrees with feature order in {config_path}."
            )
        cnot_pairs.append((control, target))
    if len(set(cnot_pairs)) != len(cnot_pairs):
        raise ValueError(f"{config_path} contains duplicate CNOT pairs.")
    return list(features), cnot_pairs


def _route_oof_rows(
    oof_df: pd.DataFrame,
    capacity: float | None = None,
) -> tuple[pd.DataFrame, float]:
    """Select routed OOF rows through the shared adaptive-router implementation."""
    required = {"stage1_oof_prob", "Class"}
    missing = required.difference(oof_df.columns)
    if missing:
        raise ValueError(f"OOF frame is missing required columns: {sorted(missing)}")
    from src.config import ROUTING_CAPACITY

    selected_capacity = ROUTING_CAPACITY if capacity is None else capacity
    routed_mask = route_batch(
        oof_df["stage1_oof_prob"].to_numpy(), capacity=selected_capacity
    )
    routed_positions = np.flatnonzero(routed_mask)
    routed_pct = (100.0 * len(routed_positions) / len(oof_df)) if len(oof_df) else 0.0
    return oof_df.iloc[routed_positions].copy(), routed_pct


def _validation_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    target_precision: float = 0.90,
) -> dict[str, float | None]:
    """Compute PR-AUC, recall at a precision target, best-threshold F1, and Brier."""
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(labels) != len(probs) or len(labels) == 0:
        raise ValueError("Validation labels and probabilities must have matching non-empty lengths.")
    if not np.all((labels == 0) | (labels == 1)) or np.unique(labels).size != 2:
        raise ValueError("Validation metrics require both binary classes (0 and 1).")
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("Validation probabilities must be finite values in [0, 1].")
    if not 0.0 < target_precision <= 1.0:
        raise ValueError(f"target_precision must be in (0, 1], got {target_precision}.")

    precision, recall, thresholds = precision_recall_curve(labels, probs)
    threshold_precision = precision[:-1]
    threshold_recall = recall[:-1]
    f1_values = np.divide(
        2.0 * threshold_precision * threshold_recall,
        threshold_precision + threshold_recall,
        out=np.zeros_like(threshold_precision),
        where=(threshold_precision + threshold_recall) > 0.0,
    )
    best_f1_index = int(np.argmax(f1_values))

    eligible = np.flatnonzero(threshold_precision >= target_precision)
    if eligible.size:
        recall_index = max(
            eligible,
            key=lambda index: (
                threshold_recall[index],
                threshold_precision[index],
                thresholds[index],
            ),
        )
        recall_at_target: float | None = float(threshold_recall[recall_index])
        target_threshold: float | None = float(thresholds[recall_index])
        achieved_precision: float | None = float(threshold_precision[recall_index])
    else:
        recall_at_target = 0.0
        target_threshold = None
        achieved_precision = None

    return {
        "pr_auc": float(average_precision_score(labels, probs)),
        "recall_at_90_percent_precision": recall_at_target,
        "precision_at_threshold_for_90pct_precision": achieved_precision,
        "threshold_for_90pct_precision": target_threshold,
        "f1_at_best_validation_threshold": float(f1_values[best_f1_index]),
        "best_validation_threshold": float(thresholds[best_f1_index]),
        "brier_score": float(brier_score_loss(labels, probs)),
    }


def _run_quantum_training(
    mode: str,
    *,
    variants: tuple[str, ...] | list[str] = ("none", "all_to_all", "correlation"),
    dataset_path: str | Path = Path("data/creditcard.csv"),
    oof_path: str | Path = Path("artifacts/oof_stage1.csv"),
    booster_path: str | Path = Path("artifacts/models/xgb_stage1.ubj"),
    split_path: str | Path = Path("artifacts/splits/split_indices.joblib"),
    cnot_path: str | Path = Path("artifacts/models/cnot_pairs.json"),
    artifacts_dir: str | Path = Path("artifacts/models"),
) -> dict[str, object]:
    """Train HQNN variants using saved Stage-1 inputs without modifying them."""
    if mode not in ("quick", "full"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'quick' or 'full'.")
    valid_variants = ("none", "all_to_all", "correlation")
    if not variants or any(variant not in valid_variants for variant in variants):
        raise ValueError(f"variants must be a non-empty selection from {valid_variants}.")
    variants = tuple(dict.fromkeys(variants))

    df = pd.read_csv(dataset_path)
    oof_df = pd.read_csv(oof_path)
    split = joblib.load(split_path)
    train_idx = np.asarray(split["train_idx"], dtype=np.int64)
    test_idx = np.asarray(split["test_idx"], dtype=np.int64)
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("Saved development and final-test indices overlap.")

    row_indices = oof_df["row_index"].to_numpy(dtype=np.int64)
    if not np.isin(row_indices, train_idx).all() or np.isin(row_indices, test_idx).any():
        raise ValueError("Saved OOF rows must belong only to the development split.")
    if len(row_indices) != len(train_idx) or set(row_indices) != set(train_idx):
        raise ValueError("Saved OOF rows do not exactly cover the saved development split.")

    booster = load_booster(str(booster_path))
    selected_features, correlation_pairs = _load_quantum_graph_config(cnot_path)
    booster_features = getattr(booster, "feature_names", None)
    if booster_features is not None and not set(selected_features).issubset(booster_features):
        raise ValueError("CNOT graph features are not all present in the saved XGBoost model.")

    routed_oof, routed_pct = _route_oof_rows(oof_df, capacity=DEFAULT_CAPACITY)
    routed_row_indices = routed_oof["row_index"].to_numpy(dtype=np.int64)
    routed_rows = df.loc[routed_row_indices]
    routed_y = routed_oof["Class"].to_numpy(dtype=np.int64)
    if not np.array_equal(routed_rows["Class"].to_numpy(dtype=np.int64), routed_y):
        raise ValueError("OOF labels do not match the dataset labels for routed rows.")

    mode_label = "quick, development only" if mode == "quick" else "full"
    print(
        f"[{mode_label}] Routed examples: {len(routed_oof)} "
        f"({routed_pct:.2f}%) | fraud={int(routed_y.sum())} | "
        f"legitimate={len(routed_y) - int(routed_y.sum())}"
    )
    print(
        f"[{mode_label}] Features: {selected_features} | "
        f"correlation CNOT pairs: {correlation_pairs}"
    )

    routed_X = extract_selected_features(
        routed_rows,
        selected_features,
    ).to_numpy(dtype=np.float64)
    train_positions, val_positions = train_test_split(
        np.arange(len(routed_y)),
        test_size=0.30,
        random_state=DEFAULT_SEED,
        stratify=routed_y,
    )
    X_train_raw = routed_X[train_positions]
    y_train = routed_y[train_positions]
    X_val_raw = routed_X[val_positions]
    y_val = routed_y[val_positions]
    routed_validation_oof = routed_oof.iloc[val_positions]
    stage1_validation_probs = routed_validation_oof["stage1_oof_prob"].to_numpy(dtype=float)

    if mode == "quick":
        if len(y_train) < 1200:
            raise ValueError(
                f"Quick mode requires 1,200 routed training rows; only {len(y_train)} are available."
            )
        subsampler = StratifiedShuffleSplit(
            n_splits=1,
            train_size=1200,
            random_state=DEFAULT_SEED,
        )
        quick_positions, _ = next(subsampler.split(X_train_raw, y_train))
        X_train_raw = X_train_raw[quick_positions]
        y_train = y_train[quick_positions]
        epochs = 3
        batch_size = DEFAULT_BATCH_SIZE
        early_stopping_patience = None
    else:
        epochs = 10
        batch_size = DEFAULT_FULL_BATCH_SIZE
        early_stopping_patience = 2

    quantum_scaler = StandardScaler()
    X_train = quantum_scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = quantum_scaler.transform(X_val_raw).astype(np.float32)
    n_train_fraud = int(np.sum(y_train == 1))
    n_train_legit = int(np.sum(y_train == 0))
    if n_train_fraud == 0 or n_train_legit == 0:
        raise ValueError("Quantum training split must contain both fraud and legitimate rows.")
    pos_weight = n_train_legit / n_train_fraud

    model_dir = Path(artifacts_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = model_dir / f"hqnn_scaler_{mode}.joblib"
    requested_variants = {}
    skipped_variants = []
    for variant in variants:
        weights_path = model_dir / f"hqnn_{variant}_{mode}.pt"
        calibrator_path = model_dir / f"hqnn_{variant}_{mode}_calibrator.json"
        if weights_path.exists() and scaler_path.exists() and calibrator_path.exists():
            skipped_variants.append(variant)
            print(f"[{mode_label}] Skipping {variant}: final weights, scaler and calibrator exist.")
        else:
            requested_variants[variant] = True
    if requested_variants:
        joblib.dump(
            {
                "scaler": quantum_scaler,
                "features": selected_features,
                "mode": mode,
                "mode_label": mode_label,
                "seed": DEFAULT_SEED,
                "train_rows": len(y_train),
            },
            scaler_path,
        )
    print(
        f"[{mode_label}] Train rows: {len(y_train)} "
        f"(fraud={n_train_fraud}, legitimate={n_train_legit}); "
        f"validation rows: {len(y_val)}; pos_weight={pos_weight:.6f}"
    )

    validation_results: list[dict[str, object]] = [
        {
            "variant": "stage1_baseline",
            "probability_source": "stage1_oof_prob",
            **_validation_metrics(y_val, stage1_validation_probs),
        }
    ]
    epoch_counts: dict[str, int] = {}
    for entanglement in variants:
        if entanglement not in requested_variants:
            epoch_counts[entanglement] = 0
            continue
        variant_pairs = correlation_pairs if entanglement == "correlation" else None

        def save_epoch_checkpoint(model, epoch_summary, variant=entanglement):
            checkpoint_path = model_dir / (
                f"hqnn_{variant}_{mode}_epoch_{epoch_summary['epoch']:02d}.pt"
            )
            save_hqnn_weights(
                model,
                filepath=checkpoint_path,
                metadata={
                    "mode": mode,
                    "mode_label": mode_label,
                    "epoch": epoch_summary["epoch"],
                    "train_loss": epoch_summary["train_loss"],
                    "validation_loss": epoch_summary["validation_loss"],
                    "seed": DEFAULT_SEED,
                    "selected_features": selected_features,
                },
            )

        model, summary = train_hqnn(
            X_train=X_train,
            y_train=y_train,
            entanglement=entanglement,
            correlation_pairs=variant_pairs,
            pos_weight=pos_weight,
            epochs=epochs,
            batch_size=batch_size,
            seed=DEFAULT_SEED,
            verbose=True,
            X_val=X_val,
            y_val=y_val,
            early_stopping_patience=early_stopping_patience,
            epoch_checkpoint=save_epoch_checkpoint,
            output_label=mode_label,
        )
        calibrator = fit_hqnn_calibrator(model, X_val=X_val, y_val=y_val)
        prediction = hqnn_predict(X_val, model)
        calibrated_probs = prediction["probability"]
        if not prediction["is_probability"] or calibrated_probs is None:
            raise RuntimeError(
                f"{entanglement} HQNN did not return calibrated validation probabilities."
            )
        validation_results.append(
            {
                "variant": entanglement,
                "probability_source": "validation-fitted Platt calibration",
                **_validation_metrics(y_val, np.asarray(calibrated_probs, dtype=float)),
            }
        )
        epochs_used = int(summary["epochs_used"])
        epoch_counts[entanglement] = epochs_used
        save_hqnn_weights(
            model,
            filepath=model_dir / f"hqnn_{entanglement}_{mode}.pt",
            metadata={
                "mode": mode,
                "mode_label": mode_label,
                "epochs_used": epochs_used,
                "seed": DEFAULT_SEED,
                "pos_weight": pos_weight,
                "selected_features": selected_features,
                "scaler_path": scaler_path.name,
                "train_rows": len(y_train),
                "validation_rows": len(y_val),
                "calibrated_on_validation_only": True,
            },
        )
        save_hqnn_calibrator(
            calibrator,
            entanglement=entanglement,
            filepath=model_dir / f"hqnn_{entanglement}_{mode}_calibrator.json",
            metadata={
                "mode": mode,
                "mode_label": mode_label,
                "epochs_used": epochs_used,
                "seed": DEFAULT_SEED,
                "validation_rows": len(y_val),
            },
        )
        print(
            f"[{mode_label}] Finished {entanglement}: epochs_used={epochs_used}, "
            f"weights=hqnn_{entanglement}_{mode}.pt, "
            f"calibrator=hqnn_{entanglement}_{mode}_calibrator.json"
        )

    summary_path = model_dir / f"hqnn_training_{mode}.json"
    summary_path.write_text(
        json.dumps(
            {
                "mode": mode,
                "mode_label": mode_label,
                "seed": DEFAULT_SEED,
                "train_rows": len(y_train),
                "validation_rows": len(y_val),
                "train_fraud": n_train_fraud,
                "train_legitimate": n_train_legit,
                "pos_weight": pos_weight,
                "epochs_used": epoch_counts,
                "skipped_variants": skipped_variants,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if requested_variants:
        joblib.dump(
            {
                "scaler": quantum_scaler,
                "features": selected_features,
                "mode": mode,
                "mode_label": mode_label,
                "seed": DEFAULT_SEED,
                "train_rows": len(y_train),
                "epochs_used": epoch_counts,
            },
            scaler_path,
        )
    baseline_metrics = validation_results[0]
    baseline_values = {
        key: float(baseline_metrics[key])
        for key in (
            "pr_auc",
            "recall_at_90_percent_precision",
            "f1_at_best_validation_threshold",
            "brier_score",
        )
    }
    for result in validation_results[1:]:
        result["delta_vs_stage1"] = {
            key: float(result[key]) - baseline_values[key]
            for key in baseline_values
        }

    report_path = model_dir.parent / "reports" / f"quantum_validation_{mode}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    validation_report = {
        "mode": mode,
        "mode_label": mode_label,
        "evaluation_rows": "routed_validation_only",
        "validation_rows": len(y_val),
        "validation_fraud": int(np.sum(y_val == 1)),
        "validation_legitimate": int(np.sum(y_val == 0)),
        "final_test_used": False,
        "metrics": validation_results,
    }
    report_path.write_text(
        json.dumps(validation_report, indent=2),
        encoding="utf-8",
    )
    print(f"[{mode_label}] Validation metrics (routed validation rows only):")
    print(json.dumps(validation_report, indent=2))
    return {
        "mode": mode,
        "routed_rows": routed_oof,
        "features": selected_features,
        "correlation_pairs": correlation_pairs,
        "epochs_used": epoch_counts,
        "skipped_variants": skipped_variants,
        "scaler_path": scaler_path,
        "summary_path": summary_path,
        "validation_report_path": report_path,
        "validation_metrics": validation_results,
    }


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
    parser = argparse.ArgumentParser(description="Train the quantum fraud specialist from saved Stage-1 artifacts.")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Quantum training mode: 'quick' development run or 'full'.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["none", "all_to_all", "correlation"],
        default=["none", "all_to_all", "correlation"],
        help="Quantum variants to train; completed variants are skipped.",
    )
    return parser.parse_args()


def _run_classical_pipeline(args):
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

    print(
        f"Mode: {args.mode} | Calibrator: {cal_report['winner']} "
        f"(sigmoid Brier={cal_report['sigmoid_brier']:.6f}, isotonic Brier={cal_report['isotonic_brier']:.6f}) | "
        f"OOF rows: {len(oof_df)} | Mean OOF prob: {oof_df['stage1_oof_prob'].mean():.6f} | "
        f"Router threshold: {threshold:.6f}"
    )


def main():
    args = parse_args()
    _run_quantum_training(args.mode, variants=args.variants)


if __name__ == "__main__":
    main()

