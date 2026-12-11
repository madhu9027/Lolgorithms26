"""Streamlit page for single-transaction fraud detection and quantum simulation routing."""

import streamlit as st

from src.pipeline.fallback import fallback_predict
from src.pipeline.predictor import compute_disagreement, predict


def render_transaction_detection_page() -> None:
    """Render the interactive transaction fraud detection and quantum simulation UI."""
    st.title("Transaction Fraud Detection (Quantum Simulation Triage)")
    st.caption(
        "Interactive single-transaction scoring, uncertainty routing to quantum simulation, "
        "classical fallback testing, and classical vs. quantum simulation disagreement."
    )

    st.subheader("Transaction & Model Inputs")
    col_id, col_prob = st.columns(2)
    with col_id:
        transaction_id = st.text_input("Transaction ID", value="tx_001")
    with col_prob:
        classical_prob = st.slider(
            "Classical Fraud Probability",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.01,
        )

    col_qsim, col_fb = st.columns(2)
    with col_qsim:
        include_quantum_sim_disagreement = st.checkbox(
            "Compare with quantum simulation probability",
            value=True,
        )
        quantum_sim_prob = st.slider(
            "Quantum Simulation Probability",
            min_value=0.0,
            max_value=1.0,
            value=0.65,
            step=0.01,
            disabled=not include_quantum_sim_disagreement,
        )
    with col_fb:
        use_fallback = st.checkbox(
            "Use classical fallback (quantum simulation bypassed)",
            value=False,
        )
        fallback_reason = st.text_input(
            "Fallback Reason (quantum simulation bypass)",
            value="quantum simulation capacity limit",
            disabled=not use_fallback,
        )

    effective_tx_id = transaction_id.strip() or "tx_001"
    if use_fallback:
        effective_reason = fallback_reason.strip() or "quantum simulation capacity limit"
        result = fallback_predict(
            effective_tx_id,
            prob=classical_prob,
            reason=effective_reason,
        )
    else:
        result = predict(effective_tx_id, prob=classical_prob)

    disagreement = (
        compute_disagreement(classical_prob, quantum_sim_prob)
        if include_quantum_sim_disagreement
        else None
    )

    st.subheader("Prediction & Quantum Simulation Routing Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("predicted_label", str(result.predicted_label))
    m2.metric("fraud_probability", f"{result.fraud_probability:.4f}")
    m3.metric("uncertainty", f"{result.uncertainty:.4f}")
    m4.metric("routed_to_quantum", str(result.routed_to_quantum))

    m5, m6, m7 = st.columns(3)
    m5.metric("model_used", result.model_used)
    m6.metric("quantum_status", result.quantum_status)
    m7.metric(
        "disagreement",
        f"{disagreement:.4f}"
        if disagreement is not None
        else "N/A (quantum simulation off)",
    )

    if result.explanation:
        st.info(result.explanation)


render_transaction_detection_page()
