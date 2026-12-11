"""Standalone unit tests for Q-Triage prediction, batch routing, disagreement, and fallback."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.fallback import fallback_predict
from src.pipeline.predictor import compute_disagreement, predict, predict_batch
from src.pipeline.result_schema import PredictionResult


def test_predict_clamping_and_quantum_simulation_label() -> None:
    """Verify predict clamps probabilities, sets labels, and uses quantum simulation wording."""
    low = predict("tx_low", -0.25)
    high = predict("tx_high", 1.25)
    mid = predict("tx_mid", 0.50)

    assert isinstance(low, PredictionResult)
    assert low.transaction_id == "tx_low"
    assert low.fraud_probability == 0.0
    assert low.predicted_label == 0
    assert low.uncertainty == 0.0
    assert low.routed_to_quantum is True
    assert low.model_used == "classical+quantum simulation"
    assert low.quantum_status == "quantum simulation"
    assert low.is_stub is False
    assert low.explanation is None

    assert high.fraud_probability == 1.0
    assert high.predicted_label == 1
    assert high.uncertainty == 0.0
    assert "quantum simulation" in high.quantum_status

    assert mid.fraud_probability == 0.5
    assert mid.predicted_label == 1
    assert mid.uncertainty == 1.0
    assert "quantum simulation" in mid.quantum_status


def test_predict_batch_and_capacity() -> None:
    """Verify batch prediction routing under capacity constraints and explicit labels."""
    assert predict_batch([]) == []

    items = [("tx_1", 0.10), ("tx_2", 0.50), ("tx_3", 0.90)]
    default_results = predict_batch(items)
    assert len(default_results) == 3
    assert [r.routed_to_quantum for r in default_results] == [False, True, False]
    assert default_results[0].model_used == "classical"
    assert default_results[0].quantum_status == "not_evaluated (quantum simulation ready)"
    assert default_results[1].model_used == "classical+quantum simulation"
    assert default_results[1].quantum_status == "quantum simulation"
    assert all(
        r.is_stub is False and "quantum simulation" in r.quantum_status
        for r in default_results
    )

    zero_cap_results = predict_batch(items, capacity=0.0)
    assert [r.routed_to_quantum for r in zero_cap_results] == [False, False, False]
    assert all(r.model_used == "classical" for r in zero_cap_results)

    clamped_results = predict_batch([("tx_neg", -0.4), ("tx_over", 1.7)], capacity=0.5)
    assert [r.fraud_probability for r in clamped_results] == [0.0, 1.0]
    assert [r.predicted_label for r in clamped_results] == [0, 1]


def test_compute_disagreement_bounds() -> None:
    """Verify disagreement computes clamped absolute probability difference."""
    assert abs(compute_disagreement(0.25, 0.75) - 0.5) < 1e-12
    assert compute_disagreement(0.30, 0.30) == 0.0
    assert abs(compute_disagreement(-0.5, 1.5) - 1.0) < 1e-12
    assert abs(compute_disagreement(1.8, 0.8) - 0.2) < 1e-12
    assert isinstance(compute_disagreement(0.1, 0.4), float)


def test_fallback_predict_bypasses_quantum_simulation() -> None:
    """Verify fallback_predict bypasses quantum simulation with explicit wording."""
    default_fb = fallback_predict("tx_fb_0", 0.50)
    assert default_fb.transaction_id == "tx_fb_0"
    assert default_fb.fraud_probability == 0.5
    assert default_fb.predicted_label == 1
    assert default_fb.uncertainty == 1.0
    assert default_fb.routed_to_quantum is False
    assert default_fb.model_used == "classical_fallback"
    assert (
        default_fb.quantum_status
        == "fallback_classical (quantum simulation capacity limit - quantum simulation bypassed)"
    )
    assert default_fb.is_stub is False
    assert (
        default_fb.explanation
        == "Fallback to classical scoring: quantum simulation capacity limit."
    )

    custom_fb = fallback_predict("tx_fb_1", -0.3, reason="simulator timeout")
    assert custom_fb.fraud_probability == 0.0
    assert custom_fb.predicted_label == 0
    assert custom_fb.routed_to_quantum is False
    assert "quantum simulation" in custom_fb.quantum_status
    assert custom_fb.explanation == "Fallback to classical scoring: simulator timeout."


def run_all_tests() -> None:
    """Execute all pipeline tests without requiring pytest."""
    test_predict_clamping_and_quantum_simulation_label()
    test_predict_batch_and_capacity()
    test_compute_disagreement_bounds()
    test_fallback_predict_bypasses_quantum_simulation()
    print("ALL_PIPELINE_TESTS_OK")


if __name__ == "__main__":
    run_all_tests()
