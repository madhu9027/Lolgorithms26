<<<<<<< HEAD
<<<<<<< HEAD
﻿import streamlit as st

st.title("Adaptive Routing")
st.write("Coming soon — stub shell.")
=======
"""Streamlit page for inspecting adaptive routing to quantum simulation."""

=======
import numpy as np
>>>>>>> f82a5ee2b39636102ffdd9e6837d886e29d09f41
import streamlit as st

<<<<<<< HEAD
from src.config import (
    DISAGREEMENT_THRESHOLD,
    MODEL_VERSION,
    QUANTUM_LABEL,
    ROUTING_CAPACITY,
    UNCERTAINTY_THRESHOLD,
)
from src.pipeline.predictor import load_artifacts, predict_batch
from src.routing.adaptive_router import actual_routed_percentage

DEFAULT_SAMPLE_PROBS = "0.08, 0.49, 0.52, 0.91, 0.45, 0.15, 0.61, 0.38"


def _parse_probabilities(raw_text: str) -> list[float]:
    """Parse comma-separated probabilities without silent clamping."""
    probs: list[float] = []
    for token in raw_text.split(","):
        stripped = token.strip()
        if not stripped:
            continue
        probs.append(float(stripped))
    return probs


def _build_uncertainty_histogram(uncertainties: list[float]) -> dict[str, int]:
    """Bin uncertainties into 5 equal intervals across [0.0, 1.0]."""
    bins = {
        "0.0-0.2": 0,
        "0.2-0.4": 0,
        "0.4-0.6": 0,
        "0.6-0.8": 0,
        "0.8-1.0": 0,
    }
    labels = list(bins.keys())
    for unc in uncertainties:
        idx = min(4, max(0, int(unc * 5)))
        bins[labels[idx]] += 1
    return bins


def _render_artifact_banner() -> None:
    """Display a friendly status message when model artifacts are missing."""
    try:
        artifact_files = load_artifacts()
        st.caption(
            f"Loaded {len(artifact_files)} artifact file(s) | Model version: {MODEL_VERSION}"
        )
    except FileNotFoundError:
        st.info(
            "Model artifacts are not present locally; evaluating sample data probabilities "
            f"without disk artifacts or live {QUANTUM_LABEL} hardware."
        )


def render_adaptive_routing_page() -> None:
    """Render interactive controls and routing analytics for quantum simulation triage."""
    st.title(f"Adaptive Routing Inspection ({QUANTUM_LABEL.title()})")
    st.caption(
        f"Batch capacity routing and disagreement inspection using sample data "
        f"(ROUTING_CAPACITY = {ROUTING_CAPACITY:.2f}, "
        f"UNCERTAINTY_THRESHOLD = {UNCERTAINTY_THRESHOLD:.2f}, "
        f"DISAGREEMENT_THRESHOLD = {DISAGREEMENT_THRESHOLD:.2f})."
    )
    _render_artifact_banner()

    col_cap, col_probs = st.columns([1, 2])
    with col_cap:
        capacity = st.slider(
            f"{QUANTUM_LABEL.title()} Routing Capacity",
            min_value=0.0,
            max_value=1.0,
            value=float(ROUTING_CAPACITY),
            step=0.01,
        )
        simulate_hqnn_disagreement = st.checkbox(
            f"Simulate calibrated {QUANTUM_LABEL} scores (sample data)",
            value=True,
        )
    with col_probs:
        raw_probs = st.text_input(
            "Sample data: transaction probabilities (comma-separated, 0.0 to 1.0)",
            value=DEFAULT_SAMPLE_PROBS,
        )

    try:
        probs = _parse_probabilities(raw_probs)
    except ValueError:
        st.error(
            "Sample data contains a non-numeric value. Enter comma-separated numbers in [0.0, 1.0]."
        )
        return

    if not probs:
        st.warning("Enter at least one sample data probability in [0.0, 1.0].")
        return

    items = [(f"tx_{idx + 1:03d}", prob) for idx, prob in enumerate(probs)]

    def _sample_hqnn_scorer(_tx_id: str, classical_prob: float) -> tuple[float, bool]:
        """Synthetic sample-data calibrated HQNN score for UI disagreement demo."""
        shifted = 0.85 if classical_prob < 0.5 else 0.15
        return shifted, True

    try:
        results = predict_batch(
            items,
            capacity=capacity,
            hqnn_fn=_sample_hqnn_scorer if simulate_hqnn_disagreement else None,
        )
    except ValueError as exc:
        st.error(f"Invalid probability or capacity input: {exc}")
        return

    routed_flags = [res.routed_to_quantum for res in results]
    total_count = len(results)
    routed_count = sum(1 for flag in routed_flags if flag)
    actual_pct = actual_routed_percentage(routed_flags)

    routed_results = [res for res in results if res.routed_to_quantum]
    classical_only_results = [res for res in results if not res.routed_to_quantum]
    flagged_count = sum(1 for res in routed_results if res.disagreement_flagged is True)
    flagged_pct = (flagged_count / len(routed_results) * 100.0) if routed_results else 0.0

    st.subheader(f"{QUANTUM_LABEL.title()} Batch Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Transactions", str(total_count))
    m2.metric(f"Routed to {QUANTUM_LABEL.title()}", str(routed_count))
    m3.metric("Actual Routed %", f"{actual_pct:.1f}%")
    m4.metric("Routed Disagreement Flagged", str(flagged_count))
    m5.metric("Routed Flagged %", f"{flagged_pct:.1f}%")

    st.subheader("Uncertainty Histogram (sample data)")
    histogram = _build_uncertainty_histogram([res.uncertainty for res in results])
    st.bar_chart(histogram)

    st.subheader(f"Classical-Only vs. {QUANTUM_LABEL.title()}-Routed Comparison")
    comparison_rows = [
        {
            "group": "Classical-Only",
            "count": len(classical_only_results),
            "avg_probability": round(
                sum(r.fraud_probability for r in classical_only_results)
                / len(classical_only_results),
                4,
            )
            if classical_only_results
            else 0.0,
            "avg_uncertainty": round(
                sum(r.uncertainty for r in classical_only_results)
                / len(classical_only_results),
                4,
            )
            if classical_only_results
            else 0.0,
            "predicted_fraud_count": sum(
                r.predicted_label for r in classical_only_results
            ),
        },
        {
            "group": f"{QUANTUM_LABEL.title()}-Routed",
            "count": len(routed_results),
            "avg_probability": round(
                sum(r.fraud_probability for r in routed_results) / len(routed_results),
                4,
            )
            if routed_results
            else 0.0,
            "avg_uncertainty": round(
                sum(r.uncertainty for r in routed_results) / len(routed_results),
                4,
            )
            if routed_results
            else 0.0,
            "predicted_fraud_count": sum(r.predicted_label for r in routed_results),
        },
    ]
    st.table(comparison_rows)

    st.subheader(f"Per-Transaction {QUANTUM_LABEL.title()} Routing Decisions")
    rows = [
        {
            "transaction_id": res.transaction_id,
            "fraud_probability": round(res.fraud_probability, 4),
            "uncertainty": round(res.uncertainty, 4),
            "routed_to_quantum_simulation": res.routed_to_quantum,
            "quantum_status": "Quantum evaluation: Not evaluated"
            if res.quantum_status == "not_evaluated"
            else res.quantum_status,
            "routing_reason": res.routing_reason,
            "disagreement_score": round(res.disagreement_score, 4)
            if res.disagreement_score is not None
            else "Not evaluated",
            "disagreement_flagged": res.disagreement_flagged
            if res.disagreement_flagged is not None
            else "Not evaluated",
            "review_recommendation": res.review_recommendation,
        }
        for res in results
    ]
    st.table(rows)
    st.caption("Disagreement does not mean the quantum model is right.")


render_adaptive_routing_page()
>>>>>>> origin/main
=======
st.title("Adaptive Uncertainty Routing (0.02 - 0.05 Capacity)")

cap = st.slider("Batch Capacity", MIN_CAPACITY, MAX_CAPACITY, DEFAULT_CAPACITY, 0.01)
res = predict_batch(np.array([0.05, 0.5, 0.49, 0.9, 0.52, 0.1]), capacity=cap)
st.write({"routed_count": res["routed_count"], "actual_pct": round(res["actual_pct"], 2), "routed_indices": res["routed_indices"]})
>>>>>>> f82a5ee2b39636102ffdd9e6837d886e29d09f41
