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
