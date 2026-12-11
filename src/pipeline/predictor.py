"""Pipeline prediction stub for Q-Triage."""

from src.pipeline.result_schema import PredictionResult


def predict(transaction_id: str) -> PredictionResult:
    """Return a stub PredictionResult until classical and quantum simulation models are wired."""
    return PredictionResult(
        transaction_id=transaction_id,
        fraud_probability=0.0,
        predicted_label=0,
        uncertainty=0.0,
        routed_to_quantum=False,
        model_used="stub",
        quantum_status="not_evaluated",
        is_stub=True,
    )
