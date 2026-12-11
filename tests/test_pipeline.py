"""Unit tests for Q-Triage prediction, routing integration, disagreement, and fallback."""

import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DISAGREEMENT_THRESHOLD, MODEL_VERSION, QUANTUM_LABEL
from src.pipeline.fallback import fallback_predict
from src.pipeline.predictor import (
    compute_disagreement,
    load_artifacts,
    predict,
    predict_batch,
)
from src.pipeline.result_schema import PredictionResult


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
    print("ALL_PIPELINE_TESTS_OK")


if __name__ == "__main__":
    run_all_tests()
