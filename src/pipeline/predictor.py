from __future__ import annotations

from typing import Any

from src.pipeline.fallback import QUANTUM_SIMULATION_NOTE, resolve_quantum_fallback


class FraudPredictor:
    """Combines XGBoost and quantum-simulation probabilities with safe fallback."""

    def __init__(self, xgb_model: Any = None, quantum_sim_model: Any = None):
        self.xgb_model = xgb_model
        self.quantum_sim_model = quantum_sim_model
        self.simulation_note = QUANTUM_SIMULATION_NOTE

    def _get_xgb_prob(self, row: dict[str, Any]) -> float:
        if "xgb_probability" in row and row["xgb_probability"] is not None:
            return max(0.0, min(1.0, float(row["xgb_probability"])))
        if self.xgb_model is not None and hasattr(self.xgb_model, "predict_proba"):
            import pandas as pd

            features = {
                k: v
                for k, v in row.items()
                if k not in {"tx_id", "xgb_probability", "quantum_simulation_probability"}
            }
            df = pd.DataFrame([features])
            probs = self.xgb_model.predict_proba(df)
            return max(0.0, min(1.0, float(probs[0][-1])))
        raise ValueError("Missing xgb_probability and no xgb_model provided.")

    def _get_quantum_sim_prob(self, row: dict[str, Any]) -> float | None:
        if "quantum_simulation_probability" in row:
            val = row["quantum_simulation_probability"]
            if val is None or isinstance(val, bool):
                return None
            return float(val)
        if self.quantum_sim_model is not None and hasattr(self.quantum_sim_model, "predict_proba"):
            import pandas as pd

            features = {
                k: v
                for k, v in row.items()
                if k not in {"tx_id", "xgb_probability", "quantum_simulation_probability"}
            }
            df = pd.DataFrame([features])
            probs = self.quantum_sim_model.predict_proba(df)
            return float(probs[0][-1])
        return None

    def predict_transaction(self, transaction: dict[str, Any]) -> dict[str, Any]:
        """Predict on a shallow copy of transaction without mutating input or models."""
        row_copy = dict(transaction)
        tx_id = str(row_copy.get("tx_id", "UNKNOWN_TX"))

        xgb_prob = self._get_xgb_prob(row_copy)
        q_prob = self._get_quantum_sim_prob(row_copy)

        resolved = resolve_quantum_fallback(
            xgb_probability=xgb_prob,
            quantum_probability=q_prob,
        )

        disagreement = resolved["disagreement_abs"]
        high_disagreement = bool(disagreement is not None and disagreement >= 0.25)
        final_prob = resolved["final_probability"]

        return {
            "tx_id": tx_id,
            "final_probability": final_prob,
            "predicted_label": "Flagged" if final_prob >= 0.5 else "Normal",
            "xgb_calibrated_probability": resolved["xgb_probability"],
            "quantum_simulation_calibrated_probability": resolved["quantum_simulation_probability"],
            "probability_disagreement": disagreement,
            "high_disagreement": high_disagreement,
            "used_fallback": resolved["used_fallback"],
            "status_note": resolved["status_note"],
            "simulation_disclaimer": self.simulation_note,
        }
