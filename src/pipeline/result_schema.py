"""Standardized prediction output schema for Q-Triage."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PredictionResult:
    """Result contract returned by the Q-Triage prediction pipeline."""

    transaction_id: str
    fraud_probability: float
    predicted_label: int
    uncertainty: float
    routed_to_quantum: bool
    model_used: str
    quantum_status: str = "not_evaluated"
    is_stub: bool = False
    explanation: Optional[str] = None
    routing_reason: str = ""
    hqnn_raw_output: Optional[float] = None
    hqnn_probability: Optional[float] = None
    disagreement_score: Optional[float] = None
    disagreement_flagged: Optional[bool] = None
    review_recommendation: str = ""
    model_version: str = ""
    classical_time_s: float = 0.0
    quantum_time_s: float = 0.0
    total_time_s: float = 0.0
    error_message: Optional[str] = None
