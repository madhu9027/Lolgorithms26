from __future__ import annotations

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
