"""Uncertainty computation for Q-Triage routing."""


def compute_uncertainty(prob: float) -> float:
    """Compute margin-based uncertainty in [0.0, 1.0] for a predicted fraud probability."""
    clamped_prob = min(1.0, max(0.0, float(prob)))
    return float(1.0 - abs(clamped_prob - 0.5) * 2.0)
