"""Streamlit page for single-transaction fraud detection and quantum simulation routing."""

import streamlit as st

from src.config import (
    DISAGREEMENT_THRESHOLD,
    MODEL_VERSION,
    QUANTUM_LABEL,
    UNCERTAINTY_THRESHOLD,
)
from src.pipeline.fallback import fallback_predict
from src.pipeline.predictor import load_artifacts, predict


def _render_artifact_banner() -> None:
    """Display a friendly status banner when saved model artifacts are absent."""
    try:
        artifact_files = load_artifacts()
        st.caption(
            f"Loaded {len(artifact_files)} artifact file(s) | Model version: {MODEL_VERSION}"
        )
    except FileNotFoundError:
        st.info(
            "Model artifacts are not present locally; running interactive scoring with "
            "user-supplied probabilities (no silent training, no quantum hardware required)."
        )


def _render_state_banner(quantum_status: str, routed_to_quantum: bool) -> None:
    """Render three visibly distinct status banners for classical, routed, and fallback."""
    if quantum_status == "fallback":
        st.warning(
            f"State: Fallback to Classical Decision ({QUANTUM_LABEL} failed or bypassed)"
        )
    elif routed_to_quantum:
        st.info(f"State: Routed to {QUANTUM_LABEL.title()}")
    else:
        st.success("State: Classical-Only | Quantum evaluation: Not evaluated")


def render_transaction_detection_page() -> None:
    """Render the interactive transaction fraud detection and quantum simulation UI."""
    st.title(f"Transaction Fraud Detection ({QUANTUM_LABEL.title()} Triage)")
    st.caption(
        f"Single-transaction threshold policy (UNCERTAINTY_THRESHOLD = {UNCERTAINTY_THRESHOLD:.2f}, "
        f"DISAGREEMENT_THRESHOLD = {DISAGREEMENT_THRESHOLD:.2f}, version = {MODEL_VERSION})."
    )
    _render_artifact_banner()

    st.subheader("Sample Data & Simulation Controls")
    scenario = st.selectbox(
        "Scenario Preset (sample data)",
        options=[
            "Interactive Controls",
            "Classical-Only (sample prob = 0.10)",
            "Quantum Simulation Routed (sample prob = 0.50)",
            "HQNN Error Fallback (sample prob = 0.50)",
        ],
    )

    col_id, col_prob = st.columns(2)
    with col_id:
        transaction_id = st.text_input("Transaction ID", value="tx_001")
    with col_prob:
        default_prob = 0.10 if "Classical-Only" in scenario else 0.50
        classical_prob = st.slider(
            "Classical Fraud Probability (sample data)",
            min_value=0.0,
            max_value=1.0,
            value=default_prob,
            step=0.01,
        )

    col_hqnn, col_fb = st.columns(2)
    with col_hqnn:
        default_hqnn_mode = (
            "Simulate HQNN error (fallback)"
            if "Fallback" in scenario
            else "Calibrated probability"
        )
        hqnn_mode = st.selectbox(
            f"HQNN ({QUANTUM_LABEL}) Output Mode",
            options=[
                "Calibrated probability",
                "Raw score only (uncalibrated)",
                "Simulate HQNN error (fallback)",
                "No HQNN attached",
            ],
            index=[
                "Calibrated probability",
                "Raw score only (uncalibrated)",
                "Simulate HQNN error (fallback)",
                "No HQNN attached",
            ].index(default_hqnn_mode),
        )
        hqnn_value = st.slider(
            f"HQNN ({QUANTUM_LABEL}) Score (sample data)",
            min_value=0.0,
            max_value=1.0,
            value=0.85,
            step=0.01,
            disabled=hqnn_mode in {"Simulate HQNN error (fallback)", "No HQNN attached"},
        )
    with col_fb:
        bypass_to_fallback = st.checkbox(
            f"Force classical fallback ({QUANTUM_LABEL} bypassed)",
            value=False,
        )
        fallback_reason = st.text_input(
            "Fallback Reason",
            value=f"{QUANTUM_LABEL} capacity limit",
            disabled=not bypass_to_fallback,
        )

    effective_tx_id = transaction_id.strip() or "tx_001"
    if bypass_to_fallback:
        result = fallback_predict(
            effective_tx_id,
            prob=classical_prob,
            reason=fallback_reason.strip() or f"{QUANTUM_LABEL} capacity limit",
        )
    elif hqnn_mode == "Simulate HQNN error (fallback)":
        def _failing_hqnn(_tx_id: str, _prob: float) -> tuple[float, bool]:
            raise RuntimeError(f"Simulated {QUANTUM_LABEL} execution failure")

        result = predict(effective_tx_id, prob=classical_prob, hqnn_fn=_failing_hqnn)
    elif hqnn_mode == "Calibrated probability":
        result = predict(
            effective_tx_id,
            prob=classical_prob,
            hqnn_output=hqnn_value,
            hqnn_calibrated=True,
        )
    elif hqnn_mode == "Raw score only (uncalibrated)":
        result = predict(
            effective_tx_id,
            prob=classical_prob,
            hqnn_output=hqnn_value,
            hqnn_calibrated=False,
        )
    else:
        result = predict(effective_tx_id, prob=classical_prob)

    _render_state_banner(result.quantum_status, result.routed_to_quantum)

    st.subheader("Prediction, Routing & Disagreement Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("predicted_label", str(result.predicted_label))
    m2.metric("fraud_probability", f"{result.fraud_probability:.4f}")
    m3.metric("uncertainty", f"{result.uncertainty:.4f}")
    m4.metric(
        "disagreement",
        f"{result.disagreement_score:.4f}"
        if result.disagreement_score is not None
        else "Not evaluated",
    )

    m5, m6, m7 = st.columns(3)
    m5.metric("model_used", result.model_used)
    m6.metric(
        "quantum_status",
        "Quantum evaluation: Not evaluated"
        if result.quantum_status == "not_evaluated"
        else result.quantum_status,
    )
    m7.metric(
        "disagreement_flagged",
        str(result.disagreement_flagged)
        if result.disagreement_flagged is not None
        else "Not evaluated",
    )

    st.write(f"**Routing reason:** {result.routing_reason}")
    st.write(f"**Review recommendation:** {result.review_recommendation}")
    if result.hqnn_raw_output is not None:
        st.write(
            f"**HQNN ({QUANTUM_LABEL}) raw output:** {result.hqnn_raw_output:.4f} "
            f"(calibrated probability: "
            f"{f'{result.hqnn_probability:.4f}' if result.hqnn_probability is not None else 'None'})"
        )
    if result.error_message:
        st.error(f"Error message: {result.error_message}")

    t1, t2, t3 = st.columns(3)
    t1.metric("classical_time_s", f"{result.classical_time_s:.6f}s")
    t2.metric("quantum_time_s", f"{result.quantum_time_s:.6f}s")
    t3.metric("total_time_s", f"{result.total_time_s:.6f}s")

    st.caption("Disagreement does not mean the quantum model is right.")


render_transaction_detection_page()
