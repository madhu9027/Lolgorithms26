"""Unit tests for Q-Triage prediction, routing integration, disagreement, and fallback."""

import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classical.xgboost_model import (
    apply_calibrator,
    compute_scale_pos_weight,
    fit_sigmoid_calibrator,
)
from src.config import DISAGREEMENT_THRESHOLD, MODEL_VERSION, QUANTUM_LABEL
from src.data.preprocessing import fit_scaler, split_dataset, transform_with_scaler
from src.pipeline.fallback import fallback_predict
from src.pipeline.predictor import (
    compute_disagreement,
    load_artifacts,
    predict,
    predict_batch,
)
from src.pipeline.result_schema import PredictionResult
from src.routing.adaptive_router import (
    actual_routed_percentage,
    fit_single_tx_threshold,
    route_batch,
    route_single_transaction,
)
from src.routing.uncertainty import compute_uncertainty


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    """Assert that calling fn raises exc_type and return the raised exception."""
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}")


def _fake_hqnn_calibrated_test_double(
    _transaction_id: str, classical_prob: float
) -> tuple[float, bool]:
    """Test double: fake calibrated HQNN returning a probability far from 0.50."""
    return (0.90 if classical_prob >= 0.50 else 0.10), True


def _fake_hqnn_raw_only_test_double(
    _transaction_id: str, _classical_prob: float
) -> tuple[float, bool]:
    """Test double: fake uncalibrated HQNN returning only a raw score."""
    return 2.75, False


def _failing_hqnn_test_double(
    _transaction_id: str, _classical_prob: float
) -> tuple[float, bool]:
    """Test double: fake HQNN that simulates a quantum simulation execution failure."""
    raise RuntimeError(f"simulated {QUANTUM_LABEL} backend failure")


def test_classical_resolved_unrouted_gives_none_not_zero() -> None:
    """Verify unrouted classical predictions leave disagreement_score as None (not 0)."""
    called = False

    def _should_not_run_test_double(tx_id: str, prob: float) -> tuple[float, bool]:
        nonlocal called
        called = True
        return _fake_hqnn_calibrated_test_double(tx_id, prob)

    result = predict("tx_classical", 0.10, hqnn_fn=_should_not_run_test_double)

    assert isinstance(result, PredictionResult)
    assert called is False
    assert result.fraud_probability == 0.10
    assert result.predicted_label == 0
    assert result.routed_to_quantum is False
    assert result.model_used == "classical"
    assert result.quantum_status == "not_evaluated"
    assert result.disagreement_score is None
    assert result.disagreement_flagged is None
    assert result.hqnn_raw_output is None
    assert result.hqnn_probability is None
    assert result.routing_reason
    assert result.review_recommendation
    assert result.model_version == MODEL_VERSION
    assert result.classical_time_s >= 0.0
    assert result.quantum_time_s == 0.0
    assert result.total_time_s >= result.classical_time_s
    assert result.is_stub is False


def test_quantum_routed_calibrated_hqnn_disagreement_and_flag() -> None:
    """Verify calibrated HQNN output computes disagreement and trips flag above threshold."""
    flagged = predict("tx_flagged", 0.50, hqnn_fn=_fake_hqnn_calibrated_test_double)

    assert flagged.routed_to_quantum is True
    assert flagged.model_used == f"classical+{QUANTUM_LABEL}"
    assert flagged.quantum_status == QUANTUM_LABEL
    assert flagged.hqnn_raw_output == 0.90
    assert flagged.hqnn_probability == 0.90
    assert flagged.disagreement_score is not None
    assert abs(flagged.disagreement_score - 0.40) < 1e-12
    assert flagged.disagreement_score > DISAGREEMENT_THRESHOLD
    assert flagged.disagreement_flagged is True
    assert "analyst review" in flagged.review_recommendation.lower()
    assert flagged.routing_reason
    assert flagged.model_version == MODEL_VERSION
    assert flagged.error_message is None

    def _close_hqnn_test_double(_tx_id: str, _prob: float) -> tuple[float, bool]:
        return 0.60, True

    unflagged = predict("tx_unflagged", 0.50, hqnn_fn=_close_hqnn_test_double)
    assert unflagged.disagreement_score is not None
    assert abs(unflagged.disagreement_score - 0.10) < 1e-12
    assert unflagged.disagreement_flagged is False

    # Boundary check: exact threshold does not trip strictly-greater flag.
    boundary_prob = round(0.50 + DISAGREEMENT_THRESHOLD, 10)

    def _boundary_hqnn_test_double(_tx_id: str, _prob: float) -> tuple[float, bool]:
        return boundary_prob, True

    boundary_result = predict("tx_boundary", 0.50, hqnn_fn=_boundary_hqnn_test_double)
    assert boundary_result.disagreement_flagged is False


def test_raw_score_only_leaves_disagreement_none() -> None:
    """Verify uncalibrated raw HQNN scores set hqnn_raw_output and keep disagreement None."""
    result = predict("tx_raw_only", 0.50, hqnn_fn=_fake_hqnn_raw_only_test_double)

    assert result.routed_to_quantum is True
    assert result.quantum_status == QUANTUM_LABEL
    assert result.hqnn_raw_output == 2.75
    assert result.hqnn_probability is None
    assert result.disagreement_score is None
    assert result.disagreement_flagged is None
    assert "disagreement not evaluated" in result.review_recommendation.lower()


def test_forced_hqnn_failure_gives_fallback_with_error_message() -> None:
    """Verify HQNN failures fall back to classical decisions with error_message populated."""
    result = predict("tx_fail", 0.50, hqnn_fn=_failing_hqnn_test_double)

    assert result.predicted_label == 1
    assert result.fraud_probability == 0.50
    assert result.quantum_status == "fallback"
    assert QUANTUM_LABEL in result.model_used
    assert result.error_message is not None
    assert "RuntimeError" in result.error_message
    assert "simulated quantum simulation backend failure" in result.error_message
    assert result.hqnn_raw_output is None
    assert result.hqnn_probability is None
    assert result.disagreement_score is None
    assert result.disagreement_flagged is None
    assert result.review_recommendation


def test_predict_batch_and_capacity_with_test_double() -> None:
    """Verify batch routing integrates minimum-one rule and test-double disagreement."""
    assert predict_batch([]) == []

    sample_probs = [0.08, 0.49, 0.52, 0.91, 0.45, 0.15, 0.61, 0.38]
    items = [(f"tx_{i + 1}", p) for i, p in enumerate(sample_probs)]
    results = predict_batch(items, hqnn_fn=_fake_hqnn_calibrated_test_double)

    assert len(results) == 8
    routed_indices = [i for i, r in enumerate(results) if r.routed_to_quantum]
    assert routed_indices == [1]  # 0.49 is most uncertain
    assert results[1].quantum_status == QUANTUM_LABEL
    assert results[1].disagreement_score is not None
    assert results[1].disagreement_flagged is True
    assert all(
        results[i].quantum_status == "not_evaluated"
        and results[i].disagreement_score is None
        for i in range(8)
        if i != 1
    )

    zero_results = predict_batch(items, capacity=0.0, hqnn_fn=_fake_hqnn_calibrated_test_double)
    assert all(
        not r.routed_to_quantum
        and r.quantum_status == "not_evaluated"
        and r.disagreement_score is None
        for r in zero_results
    )


def test_invalid_probabilities_raise_value_error() -> None:
    """Verify NaN, inf, and out-of-range probabilities raise ValueError without clamping."""
    for bad_prob in (math.nan, -0.1, 1.1, float("-inf"), float("inf")):
        _assert_raises(ValueError, predict, "tx_bad", bad_prob)
        _assert_raises(ValueError, predict_batch, [("tx_bad", bad_prob)], 0.5)
        _assert_raises(ValueError, compute_disagreement, bad_prob, 0.5)
        _assert_raises(ValueError, compute_disagreement, 0.5, bad_prob)
        _assert_raises(ValueError, fallback_predict, "tx_bad", bad_prob)


def test_compute_disagreement_valid_bounds() -> None:
    """Verify compute_disagreement returns exact absolute difference on valid inputs."""
    assert abs(compute_disagreement(0.25, 0.75) - 0.50) < 1e-12
    assert compute_disagreement(0.30, 0.30) == 0.0
    assert compute_disagreement(0.0, 1.0) == 1.0
    assert isinstance(compute_disagreement(0.1, 0.4), float)


def test_fallback_predict_explicit_quantum_simulation_fields() -> None:
    """Verify fallback_predict populates schema fields and explicit quantum simulation wording."""
    fb = fallback_predict("tx_fb", 0.50)
    assert fb.transaction_id == "tx_fb"
    assert fb.fraud_probability == 0.50
    assert fb.predicted_label == 1
    assert fb.uncertainty == 1.0
    assert fb.routed_to_quantum is False
    assert fb.quantum_status == "fallback"
    assert QUANTUM_LABEL in fb.model_used
    assert QUANTUM_LABEL in fb.routing_reason
    assert fb.disagreement_score is None
    assert fb.disagreement_flagged is None
    assert fb.model_version == MODEL_VERSION
    assert fb.is_stub is False


def test_missing_artifacts_raise_helpful_error() -> None:
    """Verify missing artifacts raise FileNotFoundError and never train silently."""
    missing_dir = Path("artifacts/_nonexistent_models_dir_for_test")
    exc = _assert_raises(FileNotFoundError, load_artifacts, missing_dir)
    assert "silent training is disabled" in str(exc).lower()

    _assert_raises(
        FileNotFoundError,
        predict,
        "tx_missing",
        0.5,
        require_artifacts=True,
        artifacts_dir=missing_dir,
    )


def test_split_and_scaler_no_leakage() -> None:
    """Verify stratified split and scaler fitting remain strictly leak-free."""
    rng = np.random.default_rng(123)
    n = 100
    df = pd.DataFrame(
        {
            "Time": rng.uniform(0, 1000, size=n),
            "Amount": rng.exponential(50.0, size=n),
            "V1": rng.normal(size=n),
            "Class": np.array([1] * 10 + [0] * 90),
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        X_dev, X_test, y_dev, y_test = split_dataset(
            df,
            test_size=0.20,
            random_state=42,
            save_path=str(Path(tmp) / "test_split_tmp.joblib"),
        )
        assert len(X_dev) + len(X_test) == len(df)
        assert len(set(X_dev.index).intersection(set(X_test.index))) == 0
        assert int(y_test.sum()) == 2

        dev_df = X_dev.copy()
        dev_df["Class"] = y_dev
        scaler = fit_scaler(dev_df, cols=["Time", "Amount"])
        scaled = transform_with_scaler(dev_df, scaler)
        assert abs(float(scaled["Time"].median())) < 1e-6


def test_spw_and_sigmoid_calibrator() -> None:
    """Verify Stage-1 class weighting and sigmoid probability calibration."""
    spw = compute_scale_pos_weight(np.array([0, 0, 0, 1]))
    assert abs(spw - 3.0) < 1e-12

    raw_p = np.linspace(0.05, 0.95, 50)
    y_true = (raw_p > 0.5).astype(float)
    cal = fit_sigmoid_calibrator(raw_p, y_true)
    out_p = apply_calibrator(raw_p, cal)
    assert np.all((out_p >= 0.0) & (out_p <= 1.0))


def test_stage1_uncertainty_and_routing_integration() -> None:
    """Verify Stage-1 array uncertainty and threshold routing integrate cleanly."""
    u = compute_uncertainty([0.0, 0.5, 1.0])
    np.testing.assert_allclose(u, [0.0, 1.0, 0.0])

    routed = route_batch([0.1, 0.5, 0.49, 0.9, 0.01], capacity=0.03)
    assert routed == [False, True, False, False, False]
    assert abs(actual_routed_percentage(routed) - 20.0) < 1e-12

    thresh = fit_single_tx_threshold([0.01, 0.02, 0.48, 0.50, 0.99], capacity=0.03)
    high_res = route_single_transaction(0.50, thresh)
    low_res = route_single_transaction(0.001, thresh)
    assert high_res["routed"] is True
    assert low_res["routed"] is False
    assert "quantum simulation" in high_res["reason"]

    _assert_raises(ValueError, route_batch, [0.5], 1.1)
    _assert_raises(ValueError, compute_uncertainty, [1.2])


def run_all_tests() -> None:
    """Execute all pipeline tests without requiring pytest."""
    test_classical_resolved_unrouted_gives_none_not_zero()
    test_quantum_routed_calibrated_hqnn_disagreement_and_flag()
    test_raw_score_only_leaves_disagreement_none()
    test_forced_hqnn_failure_gives_fallback_with_error_message()
    test_predict_batch_and_capacity_with_test_double()
    test_invalid_probabilities_raise_value_error()
    test_compute_disagreement_valid_bounds()
    test_fallback_predict_explicit_quantum_simulation_fields()
    test_missing_artifacts_raise_helpful_error()
    test_split_and_scaler_no_leakage()
    test_spw_and_sigmoid_calibrator()
    test_stage1_uncertainty_and_routing_integration()
    print("ALL_PIPELINE_TESTS_OK")


if __name__ == "__main__":
    run_all_tests()
