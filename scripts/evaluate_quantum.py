"""Evaluate saved HQNN artifacts on routed development validation rows only.

This script is read-only for model, Stage-1 OOF, and split artifacts. Its only
output is ``artifacts/reports/quantum_validation_<mode>.json``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from scripts.train import (
    DEFAULT_CAPACITY,
    DEFAULT_SEED,
    _load_quantum_graph_config,
    _route_oof_rows,
    _validation_metrics,
)
from src.quantum.feature_selection import extract_selected_features
from src.quantum.hqnn import load_hqnn_calibrator, load_hqnn_weights


def evaluate_quantum(
    mode: str,
    *,
    dataset_path: str | Path = Path("data/creditcard.csv"),
    oof_path: str | Path = Path("artifacts/oof_stage1.csv"),
    split_path: str | Path = Path("artifacts/splits/split_indices.joblib"),
    models_dir: str | Path = Path("artifacts/models"),
    cnot_path: str | Path = Path("artifacts/models/cnot_pairs.json"),
    reports_dir: str | Path = Path("artifacts/reports"),
) -> dict[str, object]:
    """Load saved artifacts, score routed validation rows, and write a JSON report."""
    if mode not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'.")

    dataset = pd.read_csv(dataset_path)
    oof = pd.read_csv(oof_path)
    split = joblib.load(split_path)
    train_indices = np.asarray(split["train_idx"], dtype=np.int64)
    final_test_indices = np.asarray(split["test_idx"], dtype=np.int64)
    if np.intersect1d(train_indices, final_test_indices).size:
        raise ValueError("Saved development and final-test indices overlap.")

    oof_indices = oof["row_index"].to_numpy(dtype=np.int64)
    if (
        not np.isin(oof_indices, train_indices).all()
        or np.isin(oof_indices, final_test_indices).any()
        or len(oof_indices) != len(train_indices)
        or set(oof_indices) != set(train_indices)
    ):
        raise ValueError("OOF rows must exactly cover the development split, excluding final test.")

    features, correlation_pairs = _load_quantum_graph_config(cnot_path)
    routed_oof, routed_pct = _route_oof_rows(oof, capacity=DEFAULT_CAPACITY)
    routed_indices = routed_oof["row_index"].to_numpy(dtype=np.int64)
    if np.isin(routed_indices, final_test_indices).any():
        raise ValueError("Routed rows unexpectedly include final-test indices.")
    routed_rows = dataset.loc[routed_indices]
    y_routed = routed_oof["Class"].to_numpy(dtype=np.int64)
    if not np.array_equal(routed_rows["Class"].to_numpy(dtype=np.int64), y_routed):
        raise ValueError("OOF labels do not match dataset labels for routed development rows.")

    _, validation_positions = train_test_split(
        np.arange(len(y_routed)),
        test_size=0.30,
        random_state=DEFAULT_SEED,
        stratify=y_routed,
    )
    validation_oof = routed_oof.iloc[validation_positions]
    validation_rows = routed_rows.iloc[validation_positions]
    y_validation = validation_oof["Class"].to_numpy(dtype=np.int64)
    stage1_probs = validation_oof["stage1_oof_prob"].to_numpy(dtype=float)
    if len(validation_rows) != 2051:
        raise ValueError(
            f"Expected 2,051 routed validation rows from the saved split and seed 42; "
            f"found {len(validation_rows)}."
        )

    raw_features = extract_selected_features(validation_rows, features).to_numpy(dtype=np.float64)
    model_dir = Path(models_dir)
    results: list[dict[str, object]] = [
        {
            "variant": "stage1_baseline",
            "probability_source": "stage1_oof_prob",
            **_validation_metrics(y_validation, stage1_probs),
        }
    ]
    print(
        f"[{mode}] Routed {len(routed_oof)} rows ({routed_pct:.2f}%); "
        f"validation rows={len(validation_rows)}, fraud={int(y_validation.sum())}, "
        f"legitimate={len(y_validation) - int(y_validation.sum())}."
    )

    for variant in ("none", "all_to_all", "correlation"):
        started = time.perf_counter()
        paths = {
            "weights": model_dir / f"hqnn_{variant}_{mode}.pt",
            "scaler": model_dir / f"hqnn_scaler_{mode}.joblib",
            "calibrator": model_dir / f"hqnn_{variant}_{mode}_calibrator.json",
        }
        missing = [name for name, path in paths.items() if not path.is_file()]
        if missing:
            for name in missing:
                print(f"[{mode}] {variant}: missing {paths[name]}; skipping variant.")
            print(f"[{mode}] {variant}: elapsed {time.perf_counter() - started:.2f}s")
            continue

        scaler_payload = joblib.load(paths["scaler"])
        if scaler_payload.get("features") != features:
            raise ValueError(f"Saved scaler features do not match {cnot_path}.")
        scaler = scaler_payload["scaler"]
        scaled_features = scaler.transform(raw_features).astype(np.float32)
        model, model_info = load_hqnn_weights(paths["weights"])
        if model_info["entanglement"] != variant:
            raise ValueError(
                f"Weights at {paths['weights']} contain variant "
                f"{model_info['entanglement']!r}, expected {variant!r}."
            )
        if variant == "correlation" and model_info["correlation_pairs"] != correlation_pairs:
            raise ValueError("Correlation weights do not match the saved cnot_pairs.json graph.")
        calibrator = load_hqnn_calibrator(paths["calibrator"])
        if not calibrator.is_fitted:
            raise ValueError(f"Calibrator at {paths['calibrator']} is not fitted.")

        model.eval()
        with torch.no_grad():
            raw_scores = model(torch.as_tensor(scaled_features, dtype=torch.float32)).cpu().numpy()
        probabilities = calibrator.predict_proba(raw_scores)[:, 1]
        result = {
            "variant": variant,
            "probability_source": "saved validation-fitted Platt calibration",
            **_validation_metrics(y_validation, probabilities),
        }
        results.append(result)
        print(
            f"[{mode}] {variant}: PR-AUC={result['pr_auc']:.6f}, "
            f"recall@90% precision={result['recall_at_90_percent_precision']:.6f}, "
            f"best-threshold F1={result['f1_at_best_validation_threshold']:.6f}, "
            f"Brier={result['brier_score']:.6f} | "
            f"elapsed {time.perf_counter() - started:.2f}s"
        )

    report = {
        "mode": mode,
        "seed": DEFAULT_SEED,
        "routing_capacity": DEFAULT_CAPACITY,
        "routed_rows": len(routed_oof),
        "routed_fraud": int(y_routed.sum()),
        "validation_rows": len(validation_rows),
        "validation_fraud": int(y_validation.sum()),
        "validation_legitimate": int(len(y_validation) - y_validation.sum()),
        "evaluation_rows": "routed_validation_only",
        "final_test_used": False,
        "metrics": results,
    }
    report_path = Path(reports_dir) / f"quantum_validation_{mode}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[{mode}] Wrote evaluation report to {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved HQNN artifacts on routed development validation rows."
    )
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    args = parser.parse_args()
    evaluate_quantum(args.mode)


if __name__ == "__main__":
    main()
