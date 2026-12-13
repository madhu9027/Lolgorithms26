"""Classical fallback prediction path for Q-Triage."""

import time
from typing import Optional

from src.config import MODEL_VERSION, QUANTUM_LABEL
from src.pipeline.result_schema import PredictionResult
from src.routing.uncertainty import compute_uncertainty


def fallback_predict(
    transaction_id: str,
    prob: float = 0.0,
    reason: str = f"{QUANTUM_LABEL} capacity limit",
    error_message: Optional[str] = None,
) -> PredictionResult:
    """Return a classical fallback PredictionResult when quantum simulation is bypassed."""
    start = time.perf_counter()
    uncertainty = compute_uncertainty(prob)
    validated_prob = float(prob)
    predicted_label = 1 if validated_prob >= 0.5 else 0
    elapsed = max(0.0, time.perf_counter() - start)

    return PredictionResult(
        transaction_id=transaction_id,
        fraud_probability=validated_prob,
        predicted_label=predicted_label,
        uncertainty=uncertainty,
        routed_to_quantum=False,
        model_used=f"classical_fallback ({QUANTUM_LABEL} bypassed)",
        quantum_status="fallback",
        is_stub=False,
        explanation=f"Fallback to classical scoring: {reason} ({QUANTUM_LABEL} bypassed).",
        routing_reason=f"Fallback to classical decision: {reason} ({QUANTUM_LABEL} bypassed)",
        hqnn_raw_output=None,
        hqnn_probability=None,
        disagreement_score=None,
        disagreement_flagged=None,
        review_recommendation=(
            f"Fallback to classical decision ({QUANTUM_LABEL} bypassed); "
            "analyst review advised if uncertainty is high."
        ),
        model_version=MODEL_VERSION,
        classical_time_s=elapsed,
        quantum_time_s=0.0,
        total_time_s=elapsed,
        error_message=error_message,
    )
