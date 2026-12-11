"""Streamlit page for inspecting adaptive routing to quantum simulation."""

import streamlit as st

from src.config import ROUTING_CAPACITY, UNCERTAINTY_THRESHOLD
from src.pipeline.predictor import predict_batch
from src.routing.adaptive_router import route_batch
from src.routing.uncertainty import compute_uncertainty

DEFAULT_SAMPLE_PROBS = "0.08, 0.49, 0.52, 0.91, 0.45, 0.15, 0.61, 0.38"


def _parse_probabilities(raw_text: str) -> list[float]:
    """Parse comma-separated probabilities and clamp each into [0.0, 1.0]."""
    probs: list[float] = []
    for token in raw_text.split(","):
        stripped = token.strip()
        if not stripped:
            continue
        value = float(stripped)
        probs.append(min(1.0, max(0.0, value)))
    return probs


def render_adaptive_routing_page() -> None:
    """Render interactive controls and routing tables for quantum simulation triage."""
    st.title("Adaptive Routing Inspection (Quantum Simulation)")
    st.caption(
        "Inspect capacity-constrained uncertainty routing between classical scoring "
        f"and quantum simulation (UNCERTAINTY_THRESHOLD = {UNCERTAINTY_THRESHOLD:.2f})."
    )

    col_cap, col_probs = st.columns([1, 2])
    with col_cap:
        capacity = st.slider(
            "Quantum Simulation Routing Capacity",
            min_value=0.0,
            max_value=1.0,
            value=float(ROUTING_CAPACITY),
            step=0.01,
        )
    with col_probs:
        raw_probs = st.text_input(
            "Sample Transaction Probabilities (comma-separated, 0.0 to 1.0)",
            value=DEFAULT_SAMPLE_PROBS,
        )

    try:
        probs = _parse_probabilities(raw_probs)
    except ValueError:
        st.error(
            "Please enter valid comma-separated numbers between 0.0 and 1.0 "
            "for quantum simulation routing inspection."
        )
        return

    if not probs:
        st.warning("Enter at least one probability value to evaluate quantum simulation routing.")
        return

    items = [(f"tx_{idx + 1:03d}", prob) for idx, prob in enumerate(probs)]
    routed_flags = route_batch(probs, capacity)
    results = predict_batch(items, capacity=capacity)

    routed_count = sum(1 for flag in routed_flags if flag)
    classical_count = len(results) - routed_count
    routed_rate = routed_count / len(results)

    st.subheader("Quantum Simulation Batch Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Transactions", str(len(results)))
    m2.metric("Routed to Quantum Simulation", str(routed_count))
    m3.metric("Classical Only", str(classical_count))
    m4.metric("Quantum Simulation Share", f"{routed_rate:.1%}")

    rows = [
        {
            "transaction_id": res.transaction_id,
            "fraud_probability": round(res.fraud_probability, 4),
            "uncertainty": round(compute_uncertainty(res.fraud_probability), 4),
            "above_uncertainty_threshold": res.uncertainty >= UNCERTAINTY_THRESHOLD,
            "routed_to_quantum_simulation": routed_flag,
            "routing_target": "quantum simulation" if routed_flag else "classical",
            "predicted_label": res.predicted_label,
            "model_used": res.model_used,
            "quantum_status": res.quantum_status,
        }
        for res, routed_flag in zip(results, routed_flags)
    ]

    st.subheader("Per-Transaction Quantum Simulation Routing Details")
    st.table(rows)


render_adaptive_routing_page()
