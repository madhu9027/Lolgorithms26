"""Unit tests for Q-Triage Stage 2 and Stage 3 quantum modules (``src/quantum/``).

All tests use clearly labelled synthetic, development-only data and temporary
directories so no real dataset or external repository files are touched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pennylane as qml
import pytest
import torch
import xgboost as xgb

from scripts import train as train_script
from scripts.train import (
    _load_quantum_graph_config,
    _route_oof_rows,
    _validation_metrics,
)
from src.config import ROUTING_CAPACITY
from src.routing.adaptive_router import route_batch
from src.quantum.circuit import (
    NUM_LAYERS,
    NUM_QUBITS,
    SYNTHETIC_DEV_CORRELATION_PAIRS,
    WEIGHTS_SHAPE,
    build_quantum_circuit,
    combine_pauli_z_expectations,
    estimate_circuit_depth,
    generate_synthetic_dev_dataset,
    get_circuit_summary,
    get_cnot_list,
    get_cnot_pairs,
    get_gate_list,
    get_layer_count,
    get_qubit_count,
    get_trainable_parameter_count,
)
from src.quantum.correlation_graph import (
    build_correlation_graph,
    filter_fraud_training_rows,
    fraud_correlation_matrix,
    plot_correlation_graph,
    select_cnot_pairs,
)
from src.quantum.feature_selection import select_top_features
from src.quantum.hqnn import (
    HQNNPlattCalibrator,
    HybridQuantumNN,
    create_cost_sensitive_loss,
    fit_hqnn_calibrator,
    hqnn_predict,
    load_correlation_cnot_list,
    load_hqnn_calibrator,
    load_hqnn_weights,
    save_hqnn_calibrator,
    save_hqnn_weights,
    train_all_hqnn_variants,
    train_hqnn,
)


def _make_synthetic_xgb_df(n_samples: int = 80, seed: int = 123) -> tuple[pd.DataFrame, pd.Series]:
    """Build a small fake V1–V28 + Time/Amount dataset (SYNTHETIC, DEVELOPMENT ONLY)."""
    rng = np.random.default_rng(seed)
    v_cols = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_samples, len(v_cols))), columns=v_cols)
    y = np.zeros(n_samples, dtype=int)
    fraud_idx = np.arange(0, n_samples, 5)
    y[fraud_idx] = 1
    df.loc[fraud_idx, "V14"] -= 2.5
    df.loc[fraud_idx, "V17"] = 0.9 * df.loc[fraud_idx, "V14"] + rng.normal(0, 0.2, len(fraud_idx))
    df.loc[fraud_idx, "V12"] = -0.8 * df.loc[fraud_idx, "V14"] + rng.normal(0, 0.2, len(fraud_idx))
    df["Time"] = rng.uniform(0, 500, size=n_samples)
    df["Amount"] = rng.exponential(40.0, size=n_samples)
    return df, pd.Series(y, name="Class")


def test_train_script_loads_features_and_pairs_from_cnot_artifact() -> None:
    config_path = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "cnot_pairs.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))

    features, pairs = _load_quantum_graph_config(config_path)

    assert features == payload["features"]
    assert pairs == [
        (int(item["control"]), int(item["target"]))
        for item in payload["pairs"]
    ]


def test_train_script_routes_oof_rows_with_adaptive_router() -> None:
    probs = np.zeros(100, dtype=float)
    probs[:3] = 0.5
    oof = pd.DataFrame(
        {
            "row_index": np.arange(len(probs)),
            "Class": np.arange(len(probs)) % 2,
            "stage1_oof_prob": probs,
        }
    )
    expected_mask = route_batch(probs, capacity=ROUTING_CAPACITY)
    expected_positions = np.flatnonzero(expected_mask)
    expected_pct = 100.0 * np.mean(expected_mask)

    routed, actual_pct = _route_oof_rows(oof)

    assert routed["row_index"].tolist() == oof.iloc[expected_positions]["row_index"].tolist()
    assert actual_pct == expected_pct


def test_validation_metrics_use_thresholds_from_validation_predictions() -> None:
    metrics = _validation_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.7, 0.9]),
    )

    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["recall_at_90_percent_precision"] == pytest.approx(1.0)
    assert metrics["f1_at_best_validation_threshold"] == pytest.approx(1.0)
    assert metrics["brier_score"] == pytest.approx(0.0375)


def test_quantum_step_leaves_stage1_artifacts_byte_for_byte_unchanged(
    tmp_path,
    monkeypatch,
) -> None:
    rng = np.random.default_rng(42)
    n_rows = 200
    feature_columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    dataset = pd.DataFrame(
        rng.normal(size=(n_rows, len(feature_columns))),
        columns=feature_columns,
    )
    labels = np.zeros(n_rows, dtype=np.int64)
    labels[:3] = 1
    labels[10::10] = 1
    dataset["Class"] = labels

    train_idx = np.arange(190)
    test_idx = np.arange(190, n_rows)
    split_path = tmp_path / "split_indices.joblib"
    joblib.dump({"train_idx": train_idx, "test_idx": test_idx}, split_path)

    oof = pd.DataFrame(
        {
            "row_index": train_idx,
            "Class": labels[train_idx],
            "stage1_oof_prob": np.where(train_idx < 6, 0.5, 0.01),
        }
    )
    oof_path = tmp_path / "oof_stage1.csv"
    oof.to_csv(oof_path, index=False)

    dataset_path = tmp_path / "creditcard.csv"
    dataset.to_csv(dataset_path, index=False)
    booster_path = tmp_path / "xgb_stage1.ubj"
    dtrain = xgb.DMatrix(
        dataset.loc[train_idx, feature_columns],
        label=labels[train_idx],
    )
    booster = xgb.train(
        {"objective": "binary:logistic", "max_depth": 2, "seed": 42},
        dtrain,
        num_boost_round=1,
    )
    booster.save_model(str(booster_path))

    features = [f"V{i}" for i in range(1, 7)]
    pairs = [
        {
            "control": index,
            "target": index + 1,
            "control_feature": features[index],
            "target_feature": features[index + 1],
            "correlation": 0.5,
            "abs_correlation": 0.5,
        }
        for index in range(5)
    ]
    cnot_path = tmp_path / "cnot_pairs.json"
    cnot_path.write_text(
        json.dumps(
            {
                "features": features,
                "qubit_mapping": {
                    feature: {"qubit": index, "feature": feature}
                    for index, feature in enumerate(features)
                },
                "pairs": pairs,
                "method": "spearman",
                "num_fraud_rows_used": int(labels[train_idx].sum()),
            }
        ),
        encoding="utf-8",
    )

    protected_paths = [oof_path, booster_path, split_path, cnot_path]
    hashes_before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in protected_paths
    }

    def fake_train_hqnn(**kwargs):
        checkpoint = kwargs.get("epoch_checkpoint")
        if checkpoint is not None:
            checkpoint(
                object(),
                {
                    "epoch": 1,
                    "train_loss": 0.5,
                    "validation_loss": 0.6,
                },
            )
        return object(), {"epochs_used": 1}

    monkeypatch.setattr(train_script, "train_hqnn", fake_train_hqnn)
    monkeypatch.setattr(
        train_script,
        "fit_hqnn_calibrator",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        train_script,
        "hqnn_predict",
        lambda *_args, **_kwargs: {
            "is_probability": True,
            "probability": [0.2, 0.8],
        },
    )
    monkeypatch.setattr(
        train_script,
        "save_hqnn_weights",
        lambda _model, filepath=None, **_kwargs: Path(filepath),
    )
    monkeypatch.setattr(
        train_script,
        "save_hqnn_calibrator",
        lambda _calibrator, entanglement, filepath=None, **_kwargs: Path(filepath),
    )

    result = train_script._run_quantum_training(
        "full",
        dataset_path=dataset_path,
        oof_path=oof_path,
        booster_path=booster_path,
        split_path=split_path,
        cnot_path=cnot_path,
        artifacts_dir=tmp_path / "models",
    )

    hashes_after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in protected_paths
    }
    assert hashes_after == hashes_before
    expected_route_mask = route_batch(
        oof["stage1_oof_prob"].to_numpy(), capacity=ROUTING_CAPACITY
    )
    expected_routed = oof.iloc[np.flatnonzero(expected_route_mask)]
    assert result["routed_rows"]["row_index"].tolist() == expected_routed["row_index"].tolist()
    assert len(result["routed_rows"]) == int(np.sum(expected_route_mask))
    assert result["features"] == features
    assert [row["variant"] for row in result["validation_metrics"]] == [
        "stage1_baseline",
        "none",
        "all_to_all",
        "correlation",
    ]
    assert result["validation_report_path"].exists()


# ---------------------------------------------------------------------------
# Circuit structure & entanglement config tests
# ---------------------------------------------------------------------------
def test_circuit_uses_six_qubits_and_two_reuploading_layers() -> None:
    assert get_qubit_count() == 6
    assert get_layer_count() == 2
    assert get_trainable_parameter_count() == 24

    qnode = build_quantum_circuit(
        entanglement="correlation",
        correlation_pairs=SYNTHETIC_DEV_CORRELATION_PAIRS,
    )
    assert len(qnode.device.wires) == 6

    gates = get_gate_list(
        entanglement="correlation",
        correlation_pairs=SYNTHETIC_DEV_CORRELATION_PAIRS,
    )
    encoding_layers = sorted({g["layer"] for g in gates if g["role"] == "encoding"})
    trainable_layers = sorted({g["layer"] for g in gates if g["role"] == "trainable"})
    assert encoding_layers == [0, 1]
    assert trainable_layers == [0, 1]
    # 6 qubits * 2 encoding gates (RY, RZ) per layer * 2 layers = 24 encoding gates
    assert sum(1 for g in gates if g["role"] == "encoding") == 24
    # 6 qubits * 2 trainable gates (RY, RZ) per layer * 2 layers = 24 trainable gates
    assert sum(1 for g in gates if g["role"] == "trainable") == 24


@pytest.mark.parametrize(
    "entanglement,pairs,expected_per_layer,expected_total",
    [
        ("none", None, 0, 0),
        ("all_to_all", None, 15, 30),
        ("correlation", SYNTHETIC_DEV_CORRELATION_PAIRS, len(SYNTHETIC_DEV_CORRELATION_PAIRS), 2 * len(SYNTHETIC_DEV_CORRELATION_PAIRS)),
    ],
)
def test_all_three_entanglement_configs_and_depths(
    entanglement: str,
    pairs: tuple[tuple[int, int], ...] | None,
    expected_per_layer: int,
    expected_total: int,
) -> None:
    per_layer = get_cnot_pairs(entanglement=entanglement, correlation_pairs=pairs)
    all_cnots = get_cnot_list(entanglement=entanglement, correlation_pairs=pairs)
    assert len(per_layer) == expected_per_layer
    assert len(all_cnots) == expected_total

    qnode = build_quantum_circuit(entanglement=entanglement, correlation_pairs=pairs)
    x_sample = torch.zeros(NUM_QUBITS, dtype=torch.float32)
    w_sample = torch.zeros(WEIGHTS_SHAPE, dtype=torch.float32)

    specs = qml.specs(qnode)(x_sample, w_sample)
    assert estimate_circuit_depth(entanglement=entanglement, correlation_pairs=pairs) == specs["resources"].depth

    summary = get_circuit_summary(entanglement=entanglement, correlation_pairs=pairs)
    assert summary["num_qubits"] == 6
    assert summary["num_layers"] == 2
    assert summary["total_cnot_count"] == expected_total
    assert summary["is_real_hardware"] is False


def test_circuit_and_hqnn_input_output_dimensions() -> None:
    qnode = build_quantum_circuit(entanglement="none")
    w = torch.zeros(WEIGHTS_SHAPE, dtype=torch.float32)

    # Single sample (6,) -> 6 Pauli-Z expectations -> 1 combined scalar
    x_single = torch.linspace(-1.0, 1.0, NUM_QUBITS, dtype=torch.float32)
    exp_single = qnode(x_single, w)
    assert len(exp_single) == 6
    combined_single = combine_pauli_z_expectations(exp_single)
    assert combined_single.ndim == 0

    # Batch (4, 6) -> 6 tensors of length 4 -> combined shape (4,)
    x_batch = x_single.unsqueeze(0).repeat(4, 1)
    exp_batch = qnode(x_batch, w)
    assert len(exp_batch) == 6
    assert all(t.shape == (4,) for t in exp_batch)
    combined_batch = combine_pauli_z_expectations(exp_batch)
    assert combined_batch.shape == (4,)

    # HQNN wrapper input/output shapes & validation
    model = HybridQuantumNN(entanglement="none")
    assert model(x_single).ndim == 0
    assert model(x_batch).shape == (4,)
    with pytest.raises(ValueError):
        model(torch.zeros((2, 5), dtype=torch.float32))


# ---------------------------------------------------------------------------
# HQNN training, prediction variability, and persistence tests
# ---------------------------------------------------------------------------
def test_small_training_run_and_input_sensitive_predictions(tmp_path) -> None:
    # Synthetic, development-only stand-in dataset
    x_syn, y_syn, meta = generate_synthetic_dev_dataset(n_samples=12, seed=42)
    assert "SYNTHETIC" in meta["label"]

    loss_w1 = create_cost_sensitive_loss(pos_weight=1.0)(torch.tensor([0.0]), torch.tensor([1.0]))
    loss_w3 = create_cost_sensitive_loss(pos_weight=3.0)(torch.tensor([0.0]), torch.tensor([1.0]))
    assert torch.isclose(loss_w3, 3.0 * loss_w1)

    model, summary = train_hqnn(
        X_train=x_syn,
        y_train=y_syn,
        entanglement="correlation",
        correlation_pairs=SYNTHETIC_DEV_CORRELATION_PAIRS,
        pos_weight=2.0,
        epochs=2,
        batch_size=6,
        lr=0.05,
        seed=42,
        verbose=False,
    )
    assert len(summary["loss_history"]) == 2
    assert all(np.isfinite(val) for val in summary["loss_history"])
    assert summary["is_real_hardware"] is False

    # Predictions must change when input changes (not hardcoded)
    x_a = torch.tensor([-2.0, -1.5, -1.0, 0.5, 1.0, 2.0], dtype=torch.float32)
    x_b = torch.tensor([2.0, 1.5, 1.0, -0.5, -1.0, -2.0], dtype=torch.float32)
    pred_a = hqnn_predict(x_a, model)
    pred_b = hqnn_predict(x_b, model)

    assert pred_a["is_probability"] is False
    assert pred_a["probability"] is None
    assert pred_a["score_type"] == "raw_uncalibrated_score"
    assert abs(pred_a["raw_score"] - pred_b["raw_score"]) > 1e-4

    # Save & load weights round-trip
    ckpt = save_hqnn_weights(
        model,
        filepath=tmp_path / "hqnn_correlation.pt",
        metadata={"dataset": "synthetic_dev_only"},
    )
    loaded_model, info = load_hqnn_weights(ckpt)
    assert info["entanglement"] == "correlation"
    pred_loaded = hqnn_predict(x_a, loaded_model)
    assert abs(pred_loaded["raw_score"] - pred_a["raw_score"]) < 1e-6


def test_training_validation_metrics_and_epoch_checkpoint_callback() -> None:
    x_train = torch.tensor(
        [
            [-1.0, 0.2, 0.4, -0.5, 0.1, 0.8],
            [0.8, -0.3, -0.6, 0.7, -0.2, -0.9],
            [-0.7, 0.4, 0.2, -0.3, 0.5, 0.6],
            [0.9, -0.5, -0.4, 0.6, -0.1, -0.7],
        ],
        dtype=torch.float32,
    )
    y_train = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    checkpoint_epochs = []

    _, summary = train_hqnn(
        X_train=x_train,
        y_train=y_train,
        X_val=x_train,
        y_val=y_train,
        entanglement="none",
        epochs=2,
        batch_size=4,
        seed=42,
        verbose=False,
        early_stopping_patience=2,
        epoch_checkpoint=lambda _model, metrics: checkpoint_epochs.append(metrics),
    )

    assert summary["epochs_used"] == 2
    assert len(summary["validation_loss_history"]) == 2
    assert [metrics["epoch"] for metrics in checkpoint_epochs] == [1, 2]
    assert all(metrics["validation_loss"] is not None for metrics in checkpoint_epochs)
    assert all(metrics["elapsed_seconds"] > 0 for metrics in checkpoint_epochs)


# ---------------------------------------------------------------------------
# Feature selection & fraud-only correlation isolation tests
# ---------------------------------------------------------------------------
def test_feature_selection_returns_six_v_features_and_blocks_class() -> None:
    X_syn, y_syn = _make_synthetic_xgb_df(n_samples=80, seed=123)
    xgb_model = xgb.XGBClassifier(
        n_estimators=10,
        max_depth=2,
        random_state=123,
        eval_metric="logloss",
    ).fit(X_syn, y_syn)

    top6 = select_top_features(xgb_model, k=6)
    assert len(top6) == 6
    assert all(name.startswith("V") and name[1:].isdigit() and 1 <= int(name[1:]) <= 28 for name in top6)
    assert "Time" not in top6 and "Amount" not in top6 and "Class" not in top6

    # Reject Class if accidentally included as an input feature
    X_leak = X_syn.copy()
    X_leak["Class"] = y_syn
    leaky_model = xgb.XGBClassifier(n_estimators=5, max_depth=2, eval_metric="logloss").fit(X_leak, y_syn)
    with pytest.raises(ValueError, match="leakage"):
        select_top_features(leaky_model, k=6)


def test_correlation_functions_use_only_passed_rows() -> None:
    cols = ["V1", "V2", "V3", "V4", "V5", "V6"]
    base = np.linspace(-2.0, 2.0, 10)

    # Dataset A: V1 and V2 positively correlated in fraud rows, negatively correlated in legit rows
    X_pos_fraud = pd.DataFrame(
        {
            "V1": base,
            "V2": base + 0.05,
            "V3": np.sin(base),
            "V4": np.cos(base),
            "V5": base**2,
            "V6": -base * 0.1,
        }
    )
    # Dataset B: V1 and V2 negatively correlated
    X_neg_fraud = X_pos_fraud.copy()
    X_neg_fraud["V2"] = -base - 0.05

    corr_pos = fraud_correlation_matrix(X_pos_fraud)
    corr_neg = fraud_correlation_matrix(X_neg_fraud)
    assert corr_pos.loc["V1", "V2"] > 0.9
    assert corr_neg.loc["V1", "V2"] < -0.9

    # Filtering fraud training rows must ignore non-fraud rows completely
    X_legit_opposite = X_neg_fraud.copy()
    X_combined = pd.concat([X_pos_fraud, X_legit_opposite], ignore_index=True)
    y_combined = np.array([1] * len(X_pos_fraud) + [0] * len(X_legit_opposite))

    filtered_fraud = filter_fraud_training_rows(X_combined, y_combined, selected_features=cols)
    assert len(filtered_fraud) == len(X_pos_fraud)
    corr_filtered = fraud_correlation_matrix(filtered_fraud)
    assert np.allclose(corr_filtered.to_numpy(), corr_pos.to_numpy(), atol=1e-12)

    # Selecting CNOT pairs must respect k <= 15 and return strongest |corr|
    cnot_pairs = select_cnot_pairs(corr_filtered, k=5)
    assert len(cnot_pairs) == 5
    assert (0, 1) in cnot_pairs

    # Too few fraud rows (< 5) falls back safely to 0 off-diagonal and [] CNOTs
    tiny_corr = fraud_correlation_matrix(X_pos_fraud.iloc[:3])
    assert tiny_corr.attrs["stability"]["fallback_applied"] is True
    assert select_cnot_pairs(tiny_corr, k=5) == []


def test_correlation_plot_saves_png(tmp_path) -> None:
    X_syn, y_syn = _make_synthetic_xgb_df(n_samples=60, seed=99)
    cols = ["V14", "V17", "V12", "V10", "V4", "V11"]
    X_fraud = filter_fraud_training_rows(X_syn, y_syn, selected_features=cols)
    corr = fraud_correlation_matrix(X_fraud)
    pairs = select_cnot_pairs(corr, k=5)

    out_png = plot_correlation_graph(
        corr,
        pairs,
        output_path=tmp_path / "corr_plot.png",
        is_synthetic=True,
    )
    assert out_png.exists()
    assert out_png.stat().st_size > 0


def test_build_correlation_graph_artifacts_and_pair_order(tmp_path) -> None:
    X_syn, y_syn = _make_synthetic_xgb_df(n_samples=120, seed=321)
    train_df = X_syn.copy()
    train_df["Class"] = y_syn

    booster = xgb.XGBClassifier(
        n_estimators=20,
        max_depth=3,
        random_state=321,
        eval_metric="logloss",
    ).fit(train_df.drop(columns=["Class"]), y_syn)

    result = build_correlation_graph(
        train_df,
        booster,
        k=5,
        json_path=tmp_path / "cnot_pairs.json",
        graph_path=tmp_path / "correlation_graph.png",
    )

    features = result["features"]
    corr = result["correlation_matrix"]
    pairs = result["cnot_pairs"]
    assert len(features) == 6
    assert all(name.startswith("V") for name in features)
    assert corr.shape == (6, 6)
    assert np.allclose(corr.to_numpy(), corr.to_numpy().T)
    assert len(pairs) == 5

    abs_values = [abs(corr.iloc[i, j]) for i, j in pairs]
    assert abs_values == sorted(abs_values, reverse=True)
    assert (tmp_path / "cnot_pairs.json").exists()
    assert (tmp_path / "correlation_graph.png").exists()

    import json

    payload = json.loads((tmp_path / "cnot_pairs.json").read_text(encoding="utf-8"))
    assert payload["features"] == features
    assert payload["method"] == "spearman"
    assert payload["num_fraud_rows_used"] == int(train_df["Class"].sum())
    assert len(payload["pairs"]) == 5


def test_build_correlation_graph_uses_only_passed_rows(tmp_path) -> None:
    X_syn, y_syn = _make_synthetic_xgb_df(n_samples=100, seed=55)
    train_df = X_syn.copy()
    train_df["Class"] = y_syn

    booster = xgb.XGBClassifier(
        n_estimators=10,
        max_depth=2,
        random_state=55,
        eval_metric="logloss",
    ).fit(train_df.drop(columns=["Class"]), y_syn)

    fraud_df = train_df.loc[train_df["Class"] == 1].copy()
    fraud_df["V14"] = np.linspace(-3.0, 3.0, len(fraud_df))
    fraud_df["V10"] = -fraud_df["V14"]

    result = build_correlation_graph(
        fraud_df,
        booster,
        k=5,
        json_path=tmp_path / "passed_cnot_pairs.json",
        graph_path=tmp_path / "passed_correlation_graph.png",
    )

    corr = result["correlation_matrix"]
    assert result["num_fraud_rows_used"] == len(fraud_df)
    expected = fraud_correlation_matrix(
        fraud_df.loc[:, result["features"]]
    )
    assert np.allclose(corr.to_numpy(), expected.to_numpy())


# ---------------------------------------------------------------------------
# Probability calibration & quick-mode 3-variant training tests
# ---------------------------------------------------------------------------
def test_platt_calibration_requires_fitted_validation_data(tmp_path) -> None:
    x_syn, y_syn, _ = generate_synthetic_dev_dataset(n_samples=24, seed=42)
    x_train, y_train = x_syn[:12], y_syn[:12]
    x_val, y_val = x_syn[12:], y_syn[12:]

    model, _ = train_hqnn(
        X_train=x_train,
        y_train=y_train,
        entanglement="none",
        epochs=1,
        batch_size=6,
        seed=42,
        verbose=False,
    )

    # Before fitting calibration, output must be labelled a raw score (not probability)
    unfitted = HQNNPlattCalibrator()
    pred_uncalibrated = hqnn_predict(x_val[0], model, calibrator=unfitted)
    assert pred_uncalibrated["is_probability"] is False
    assert pred_uncalibrated["probability"] is None
    assert "raw score" in pred_uncalibrated["probability_status"].lower()

    # Single-class validation data must be rejected safely
    with pytest.raises(ValueError, match="both legitimate"):
        fit_hqnn_calibrator(model, x_val[:4], torch.zeros(4, dtype=torch.int64))

    # Fit Platt scaling strictly on validation split
    calibrator = fit_hqnn_calibrator(model, x_val, y_val)
    assert calibrator.is_fitted is True
    assert calibrator.n_val_samples == len(y_val)

    pred_cal = hqnn_predict(x_val, model)
    assert pred_cal["is_probability"] is True
    assert isinstance(pred_cal["probability"], list)
    assert len(pred_cal["probability"]) == len(x_val)
    assert all(0.0 <= p <= 1.0 for p in pred_cal["probability"])

    cal_path = save_hqnn_calibrator(calibrator, "none", filepath=tmp_path / "cal.json")
    loaded_cal = load_hqnn_calibrator(cal_path)
    pred_reloaded = hqnn_predict(x_val[0], model, calibrator=loaded_cal)
    assert abs(pred_reloaded["probability"] - pred_cal["probability"][0]) < 1e-9


def test_train_all_variants_quick_mode_same_data_and_seed(tmp_path) -> None:
    x_syn, y_syn, _ = generate_synthetic_dev_dataset(n_samples=24, seed=42)
    x_train, y_train = x_syn[:12], y_syn[:12]
    x_val, y_val = x_syn[12:], y_syn[12:]
    selected_features = ["V14", "V17", "V12", "V10", "V4", "V11"]

    result = train_all_hqnn_variants(
        X_train=x_train,
        y_train=y_train,
        X_val=x_val,
        y_val=y_val,
        correlation_pairs=SYNTHETIC_DEV_CORRELATION_PAIRS,
        selected_features=selected_features,
        mode="quick",
        seed=42,
        artifacts_dir=tmp_path,
        save_artifacts=True,
        verbose=False,
    )

    assert result["mode"] == "quick"
    assert result["seed"] == 42
    assert set(result["variants"].keys()) == {"none", "all_to_all", "correlation"}

    for name, bundle in result["variants"].items():
        assert (tmp_path / f"hqnn_{name}.pt").exists()
        assert (tmp_path / f"hqnn_{name}_calibrator.json").exists()
        assert bundle["calibrator"].is_fitted is True
        pred = hqnn_predict(x_val[0], bundle["model"])
        assert pred["is_probability"] is True
        assert 0.0 <= pred["probability"] <= 1.0

    cnot_payload = load_correlation_cnot_list(artifacts_dir=tmp_path)
    assert cnot_payload["cnot_pairs"] == list(SYNTHETIC_DEV_CORRELATION_PAIRS)
    assert cnot_payload["selected_features"] == selected_features
