"""Prediction pipeline entry point for Q-Triage."""

from src.config import QUANTUM_LABEL, ROUTING_CAPACITY, UNCERTAINTY_THRESHOLD
from src.pipeline.result_schema import PredictionResult
from src.routing.adaptive_router import route_batch
from src.routing.uncertainty import compute_uncertainty


def predict(transaction_id: str, prob: float = 0.0) -> PredictionResult:
    """Produce a PredictionResult with uncertainty-based quantum simulation routing."""
    prob = min(1.0, max(0.0, float(prob)))
    uncertainty = compute_uncertainty(prob)
    routed = route_batch([prob], ROUTING_CAPACITY)[0] or uncertainty >= UNCERTAINTY_THRESHOLD
    predicted_label = 1 if prob >= 0.5 else 0

    if routed:
        model_used = "classical+quantum simulation"
        quantum_status = QUANTUM_LABEL
    else:
        model_used = "classical"
        quantum_status = "not_evaluated (quantum simulation ready)"

    return PredictionResult(
        transaction_id=transaction_id,
        fraud_probability=prob,
        predicted_label=predicted_label,
        uncertainty=uncertainty,
        routed_to_quantum=routed,
        model_used=model_used,
        quantum_status=quantum_status,
        is_stub=False,
        explanation=None,
    )
