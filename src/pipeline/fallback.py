"""Classical fallback prediction path for Q-Triage."""

from src.pipeline.result_schema import PredictionResult
from src.routing.uncertainty import compute_uncertainty


def fallback_predict(
    transaction_id: str,
    prob: float = 0.0,
    reason: str = "quantum simulation capacity limit",
) -> PredictionResult:
    """Return a classical fallback PredictionResult when quantum simulation is bypassed."""
    clamped_prob = min(1.0, max(0.0, float(prob)))
    uncertainty = compute_uncertainty(clamped_prob)
    predicted_label = 1 if clamped_prob >= 0.5 else 0

    return PredictionResult(
        transaction_id=transaction_id,
        fraud_probability=clamped_prob,
        predicted_label=predicted_label,
        uncertainty=uncertainty,
        routed_to_quantum=False,
        model_used="classical_fallback",
        quantum_status=f"fallback_classical ({reason} - quantum simulation bypassed)",
        is_stub=False,
        explanation=f"Fallback to classical scoring: {reason}.",
    )
