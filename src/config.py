"""Shared pipeline configuration constants for Q-Triage."""

ROUTING_CAPACITY: float = 0.03

# Placeholder threshold; to be replaced by Madhu's fitted value from train/val data
# (never use test-set labels to choose or tune thresholds).
UNCERTAINTY_THRESHOLD: float = 0.50

# Placeholder disagreement threshold chosen without test labels.
DISAGREEMENT_THRESHOLD: float = 0.30

QUANTUM_LABEL: str = "quantum simulation"
MODEL_VERSION: str = "0.1.0-qsim"
