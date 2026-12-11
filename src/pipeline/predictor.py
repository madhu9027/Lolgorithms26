"""Prediction pipeline entry points for Q-Triage."""

from src.config import QUANTUM_LABEL, ROUTING_CAPACITY, UNCERTAINTY_THRESHOLD
from src.pipeline.result_schema import PredictionResult
from src.routing.adaptive_router import route_batch
from src.routing.uncertainty import compute_uncertainty


def _clamp_prob(prob: float) -> float:
    """Clamp a probability value into [0.0, 1.0]."""
    return min(1.0, max(0.0, float(prob)))


def _build_prediction_result(
    transaction_id: str,
    prob: float,
    routed: bool,
    uncertainty: float | None = None,
) -> PredictionResult:
    """Construct a PredictionResult with explicit quantum simulation labeling."""
    computed_uncertainty = (
        compute_uncertainty(prob) if uncertainty is None else uncertainty
    )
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
        uncertainty=computed_uncertainty,
        routed_to_quantum=routed,
        model_used=model_used,
        quantum_status=quantum_status,
        is_stub=False,
        explanation=None,
    )


def predict(transaction_id: str, prob: float = 0.0) -> PredictionResult:
    """Produce a PredictionResult with uncertainty-based quantum simulation routing."""
    clamped_prob = _clamp_prob(prob)
    uncertainty = compute_uncertainty(clamped_prob)
    routed = (
        route_batch([clamped_prob], ROUTING_CAPACITY)[0]
        or uncertainty >= UNCERTAINTY_THRESHOLD
    )
    return _build_prediction_result(
        transaction_id=transaction_id,
        prob=clamped_prob,
        routed=routed,
        uncertainty=uncertainty,
    )


def predict_batch(
    items: list[tuple[str, float]],
    capacity: float | None = None,
) -> list[PredictionResult]:
    """Produce PredictionResults for a batch using capacity-constrained routing."""
    if not items:
        return []

    effective_capacity = ROUTING_CAPACITY if capacity is None else capacity
    clamped_probs = [_clamp_prob(prob) for _, prob in items]
    routed_flags = route_batch(clamped_probs, effective_capacity)

    return [
        _build_prediction_result(transaction_id=tx_id, prob=prob, routed=routed)
        for (tx_id, _), prob, routed in zip(items, clamped_probs, routed_flags)
    ]


def compute_disagreement(classical_prob: float, quantum_sim_prob: float) -> float:
    """Compute absolute probability disagreement between classical and quantum simulation models."""
    clamped_classical = _clamp_prob(classical_prob)
    clamped_quantum = _clamp_prob(quantum_sim_prob)
    return float(abs(clamped_classical - clamped_quantum))
