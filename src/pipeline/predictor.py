<<<<<<< HEAD
﻿from __future__ import annotations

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
=======
"""Prediction pipeline entry points for Q-Triage."""

from collections.abc import Callable, Sequence
import math
from pathlib import Path
import time
from typing import Any

from src.config import (
    DISAGREEMENT_THRESHOLD,
    MODEL_VERSION,
    QUANTUM_LABEL,
    ROUTING_CAPACITY,
    UNCERTAINTY_THRESHOLD,
)
from src.pipeline.result_schema import PredictionResult
from src.routing.adaptive_router import route_batch, route_batch_with_reasons
from src.routing.uncertainty import compute_uncertainty

DEFAULT_ARTIFACTS_DIR = Path("artifacts/models")

HQNNScorer = Callable[[str, float], tuple[float, bool] | float | dict[str, Any]]


def _validate_probability(prob: float, name: str = "prob") -> float:
    """Validate that a probability is finite and within [0.0, 1.0] (no clamping)."""
    value = float(prob)
    if math.isnan(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0] and not NaN, got {prob!r}")
    return value


def load_artifacts(artifacts_dir: str | Path | None = None) -> list[Path]:
    """Locate saved model artifacts or raise a helpful FileNotFoundError.

    Silent model training is never performed when artifacts are missing.
    """
    target_dir = DEFAULT_ARTIFACTS_DIR if artifacts_dir is None else Path(artifacts_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(
            f"Model artifacts directory '{target_dir}' was not found. "
            "Train and export classical and quantum simulation models before running "
            "artifact-backed inference; silent training is disabled."
        )

    artifact_files = sorted(p for p in target_dir.iterdir() if p.is_file())
    if not artifact_files:
        raise FileNotFoundError(
            f"No model artifact files were found in '{target_dir}'. "
            "Train and export classical and quantum simulation models before running "
            "artifact-backed inference; silent training is disabled."
        )
    return artifact_files


def _parse_hqnn_response(
    response: tuple[float, bool] | float | dict[str, Any],
    default_calibrated: bool,
) -> tuple[float, bool]:
    """Normalize an HQNN scorer response into (numeric_output, is_calibrated)."""
    if isinstance(response, tuple):
        if len(response) != 2:
            raise ValueError(
                f"HQNN tuple response must have length 2 (value, is_calibrated), got {len(response)}"
            )
        raw_val, is_cal = response
        return float(raw_val), bool(is_cal)

    if isinstance(response, dict):
        is_cal = bool(
            response.get("calibrated", response.get("is_calibrated", default_calibrated))
        )
        if "probability" in response and response["probability"] is not None:
            raw_val = response["probability"]
            is_cal = bool(response.get("calibrated", response.get("is_calibrated", True)))
        elif "raw_output" in response:
            raw_val = response["raw_output"]
        elif "value" in response:
            raw_val = response["value"]
        else:
            raise ValueError(
                "HQNN dict response must include 'probability', 'raw_output', or 'value'."
            )
        return float(raw_val), is_cal

    return float(response), bool(default_calibrated)


def _evaluate_transaction(
    *,
    transaction_id: str,
    classical_prob: float,
    uncertainty: float,
    routed: bool,
    routing_reason: str,
    classical_time_s: float,
    hqnn_fn: HQNNScorer | None = None,
    hqnn_output: float | None = None,
    hqnn_calibrated: bool = False,
) -> PredictionResult:
    """Evaluate a single transaction after classical scoring and routing decision."""
    predicted_label = 1 if classical_prob >= 0.5 else 0

    if not routed:
        return PredictionResult(
            transaction_id=transaction_id,
            fraud_probability=classical_prob,
            predicted_label=predicted_label,
            uncertainty=uncertainty,
            routed_to_quantum=False,
            model_used="classical",
            quantum_status="not_evaluated",
            is_stub=False,
            explanation=None,
            routing_reason=routing_reason,
            hqnn_raw_output=None,
            hqnn_probability=None,
            disagreement_score=None,
            disagreement_flagged=None,
            review_recommendation=(
                f"No analyst review needed (classical resolved; {QUANTUM_LABEL} not evaluated)."
            ),
            model_version=MODEL_VERSION,
            classical_time_s=classical_time_s,
            quantum_time_s=0.0,
            total_time_s=classical_time_s,
            error_message=None,
        )

    quantum_start = time.perf_counter()
    hqnn_raw_output: float | None = None
    hqnn_probability: float | None = None
    disagreement_score: float | None = None
    disagreement_flagged: bool | None = None
    error_message: str | None = None

    try:
        if hqnn_fn is not None:
            raw_val, is_calibrated = _parse_hqnn_response(
                hqnn_fn(transaction_id, classical_prob),
                hqnn_calibrated,
            )
        elif hqnn_output is not None:
            raw_val = float(hqnn_output)
            is_calibrated = bool(hqnn_calibrated)
        else:
            quantum_time_s = max(0.0, time.perf_counter() - quantum_start)
            return PredictionResult(
                transaction_id=transaction_id,
                fraud_probability=classical_prob,
                predicted_label=predicted_label,
                uncertainty=uncertainty,
                routed_to_quantum=True,
                model_used=f"classical+{QUANTUM_LABEL}",
                quantum_status=QUANTUM_LABEL,
                is_stub=False,
                explanation=None,
                routing_reason=routing_reason,
                hqnn_raw_output=None,
                hqnn_probability=None,
                disagreement_score=None,
                disagreement_flagged=None,
                review_recommendation=(
                    f"Routed to {QUANTUM_LABEL}; awaiting calibrated HQNN probability "
                    "to evaluate disagreement."
                ),
                model_version=MODEL_VERSION,
                classical_time_s=classical_time_s,
                quantum_time_s=quantum_time_s,
                total_time_s=classical_time_s + quantum_time_s,
                error_message=None,
            )

        if math.isnan(raw_val) or math.isinf(raw_val):
            raise ValueError(f"HQNN output must be finite, got {raw_val!r}")

        hqnn_raw_output = float(raw_val)
        if is_calibrated:
            hqnn_probability = _validate_probability(raw_val, "hqnn_probability")
            disagreement_score = compute_disagreement(classical_prob, hqnn_probability)
            disagreement_flagged = disagreement_score > DISAGREEMENT_THRESHOLD
            if disagreement_flagged:
                review_recommendation = (
                    f"Analyst review recommended: disagreement {disagreement_score:.4f} "
                    f"exceeds threshold {DISAGREEMENT_THRESHOLD:.2f} "
                    f"(classical vs. {QUANTUM_LABEL})."
                )
            else:
                review_recommendation = (
                    f"No escalation needed: disagreement {disagreement_score:.4f} "
                    f"within threshold {DISAGREEMENT_THRESHOLD:.2f} "
                    f"({QUANTUM_LABEL} calibrated)."
                )
        else:
            review_recommendation = (
                f"Uncalibrated {QUANTUM_LABEL} raw score recorded; "
                "disagreement not evaluated."
            )

        quantum_time_s = max(0.0, time.perf_counter() - quantum_start)
        return PredictionResult(
            transaction_id=transaction_id,
            fraud_probability=classical_prob,
            predicted_label=predicted_label,
            uncertainty=uncertainty,
            routed_to_quantum=True,
            model_used=f"classical+{QUANTUM_LABEL}",
            quantum_status=QUANTUM_LABEL,
            is_stub=False,
            explanation=None,
            routing_reason=routing_reason,
            hqnn_raw_output=hqnn_raw_output,
            hqnn_probability=hqnn_probability,
            disagreement_score=disagreement_score,
            disagreement_flagged=disagreement_flagged,
            review_recommendation=review_recommendation,
            model_version=MODEL_VERSION,
            classical_time_s=classical_time_s,
            quantum_time_s=quantum_time_s,
            total_time_s=classical_time_s + quantum_time_s,
            error_message=None,
        )
    except Exception as exc:
        quantum_time_s = max(0.0, time.perf_counter() - quantum_start)
        error_message = f"{type(exc).__name__}: {exc}"
        return PredictionResult(
            transaction_id=transaction_id,
            fraud_probability=classical_prob,
            predicted_label=predicted_label,
            uncertainty=uncertainty,
            routed_to_quantum=True,
            model_used=f"classical_fallback ({QUANTUM_LABEL} error)",
            quantum_status="fallback",
            is_stub=False,
            explanation=f"Fallback to classical decision after {QUANTUM_LABEL} error.",
            routing_reason=routing_reason,
            hqnn_raw_output=None,
            hqnn_probability=None,
            disagreement_score=None,
            disagreement_flagged=None,
            review_recommendation=(
                f"Fallback to classical decision due to {QUANTUM_LABEL} error; "
                "manual review advised."
            ),
            model_version=MODEL_VERSION,
            classical_time_s=classical_time_s,
            quantum_time_s=quantum_time_s,
            total_time_s=classical_time_s + quantum_time_s,
            error_message=error_message,
        )


def predict(
    transaction_id: str,
    prob: float = 0.0,
    *,
    hqnn_fn: HQNNScorer | None = None,
    hqnn_output: float | None = None,
    hqnn_calibrated: bool = False,
    uncertainty_threshold: float | None = None,
    require_artifacts: bool = False,
    artifacts_dir: str | Path | None = None,
) -> PredictionResult:
    """Produce a PredictionResult using single-transaction uncertainty threshold routing."""
    if require_artifacts:
        load_artifacts(artifacts_dir)

    classical_start = time.perf_counter()
    classical_prob = _validate_probability(prob, "prob")
    uncertainty = compute_uncertainty(classical_prob)
    threshold = (
        UNCERTAINTY_THRESHOLD
        if uncertainty_threshold is None
        else _validate_probability(uncertainty_threshold, "uncertainty_threshold")
    )
    routed = uncertainty >= threshold
    classical_time_s = max(0.0, time.perf_counter() - classical_start)

    if routed:
        routing_reason = (
            f"Routed to {QUANTUM_LABEL}: uncertainty {uncertainty:.4f} >= "
            f"threshold {threshold:.4f}"
        )
    else:
        routing_reason = (
            f"Classical-only: uncertainty {uncertainty:.4f} < "
            f"threshold {threshold:.4f} ({QUANTUM_LABEL} not evaluated)"
        )

    return _evaluate_transaction(
        transaction_id=transaction_id,
        classical_prob=classical_prob,
        uncertainty=uncertainty,
        routed=routed,
        routing_reason=routing_reason,
        classical_time_s=classical_time_s,
        hqnn_fn=hqnn_fn,
        hqnn_output=hqnn_output,
        hqnn_calibrated=hqnn_calibrated,
    )


def predict_batch(
    items: Sequence[tuple[str, float]],
    capacity: float | None = None,
    *,
    hqnn_fn: HQNNScorer | None = None,
    require_artifacts: bool = False,
    artifacts_dir: str | Path | None = None,
) -> list[PredictionResult]:
    """Produce PredictionResults for a batch using capacity-constrained routing."""
    if require_artifacts:
        load_artifacts(artifacts_dir)

    effective_capacity = ROUTING_CAPACITY if capacity is None else capacity
    if not items:
        route_batch([], effective_capacity)
        return []

    classical_start = time.perf_counter()
    tx_ids = [tx_id for tx_id, _ in items]
    probs = [_validate_probability(prob, "prob") for _, prob in items]
    uncertainties = [compute_uncertainty(prob) for prob in probs]
    decisions = route_batch_with_reasons(
        probs,
        effective_capacity,
        transaction_ids=tx_ids,
    )
    classical_per_item = max(0.0, time.perf_counter() - classical_start) / len(items)

    return [
        _evaluate_transaction(
            transaction_id=tx_id,
            classical_prob=prob,
            uncertainty=unc,
            routed=routed,
            routing_reason=reason,
            classical_time_s=classical_per_item,
            hqnn_fn=hqnn_fn,
        )
        for tx_id, prob, unc, (routed, reason) in zip(
            tx_ids, probs, uncertainties, decisions
        )
    ]


def compute_disagreement(classical_prob: float, quantum_sim_prob: float) -> float:
    """Compute absolute probability disagreement between classical and quantum simulation models.

    Raises ValueError if either probability is NaN or outside [0.0, 1.0].
    """
    validated_classical = _validate_probability(classical_prob, "classical_prob")
    validated_quantum = _validate_probability(quantum_sim_prob, "quantum_sim_prob")
    return float(round(abs(validated_classical - validated_quantum), 12))
>>>>>>> origin/main
