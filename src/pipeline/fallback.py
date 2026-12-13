<<<<<<< HEAD
﻿from __future__ import annotations

from typing import Any

QUANTUM_SIMULATION_NOTE = (
    "Quantum outputs in Q-Triage come from a classical quantum simulation "
    "(not real quantum hardware)."
)


def resolve_quantum_fallback(
    xgb_probability: float,
    quantum_probability: float | None = None,
    reason: str = "Quantum simulation output unavailable; fell back to XGBoost probability.",
) -> dict[str, Any]:
    """Return a safe, explicit prediction payload when quantum simulation is absent or invalid."""
    xgb_prob = max(0.0, min(1.0, float(xgb_probability)))

    has_valid_quantum = (
        quantum_probability is not None
        and not isinstance(quantum_probability, bool)
        and 0.0 <= float(quantum_probability) <= 1.0
    )

    if has_valid_quantum:
        q_prob = float(quantum_probability)
        disagreement = abs(xgb_prob - q_prob)
        return {
            "final_probability": round(0.5 * (xgb_prob + q_prob), 6),
            "xgb_probability": round(xgb_prob, 6),
            "quantum_simulation_probability": round(q_prob, 6),
            "disagreement_abs": round(disagreement, 6),
            "used_fallback": False,
            "status_note": "Combined XGBoost and quantum simulation probabilities.",
            "simulation_disclaimer": QUANTUM_SIMULATION_NOTE,
        }

    return {
        "final_probability": round(xgb_prob, 6),
        "xgb_probability": round(xgb_prob, 6),
        "quantum_simulation_probability": None,
        "disagreement_abs": None,
        "used_fallback": True,
        "status_note": reason,
        "simulation_disclaimer": QUANTUM_SIMULATION_NOTE,
    }
=======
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
>>>>>>> origin/main
