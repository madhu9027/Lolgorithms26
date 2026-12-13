<<<<<<< HEAD
import html
import plotly.graph_objects as go
import streamlit as st
from src.pipeline.fallback import QUANTUM_SIMULATION_NOTE
from src.pipeline.predictor import FraudPredictor
from src.ui_helpers import stub_banner

SAMPLE_TXS = {
    "TX_101 (Stub: Both scores available)": {
        "tx_id": "TX_101",
        "Amount": 215.00,
        "xgb_probability": 0.78,
        "quantum_simulation_probability": 0.64,
    },
    "TX_102 (Stub: Quantum simulation missing -> fallback)": {
        "tx_id": "TX_102",
        "Amount": 42.00,
        "xgb_probability": 0.12,
        "quantum_simulation_probability": None,
    },
}

st.markdown(
    """
    <div class="nb-hero">
        <div class="nb-hero-badges">
            <span class="nb-sticker nb-lime nb-tilt-left">Stage 1 &amp; 2 • Live Triage</span>
            <span class="nb-sticker nb-teal nb-tilt-right">Quantum Simulation Fallback</span>
        </div>
        <div class="nb-hero-title">🔍 Transaction Detection</div>
        <p class="nb-hero-sub">
            Per-transaction fraud scoring combining calibrated <b>XGBoost</b> with a
            <b>quantum simulation</b> (classical simulator, not real quantum hardware) and
            automatic XGBoost fallback whenever quantum simulation output is missing.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(QUANTUM_SIMULATION_NOTE)
stub_banner()

with st.container(border=True):
    st.markdown('<div class="nb-card-title">Stub Transaction Input Controls</div>', unsafe_allow_html=True)
    ctrl_left, ctrl_right = st.columns([3, 2], gap="large")
    with ctrl_left:
        choice = st.selectbox("Select a sample transaction", list(SAMPLE_TXS.keys()))
    tx_input = dict(SAMPLE_TXS[choice])
    with ctrl_right:
        amount = st.number_input(
            "Transaction Amount (must be >= 0)",
            min_value=0.0,
            max_value=100000.0,
            value=float(tx_input["Amount"]),
            step=1.0,
        )
    tx_input["Amount"] = float(amount)

predictor = FraudPredictor()
result = predictor.predict_transaction(tx_input)

is_flagged = result["predicted_label"] == "Flagged"
status_badge_cls = "nb-orange" if is_flagged else "nb-emerald"
mode_badge_cls = "nb-yellow" if result["used_fallback"] else "nb-lime"
mode_label = "Fallback: XGBoost Only" if result["used_fallback"] else "Hybrid: XGBoost + Quantum Simulation"
q_score_display = (
    f"{result['quantum_simulation_calibrated_probability']:.2%}"
    if result["quantum_simulation_calibrated_probability"] is not None
    else "UNAVAILABLE"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Transaction ID", result["tx_id"])
k2.metric("Final Fraud Probability", f"{result['final_probability']:.2%}")
k3.metric("Predicted Status", result["predicted_label"])
k4.metric("Quantum Simulation", q_score_display)

st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

col_left, col_right = st.columns([1.15, 1.35], gap="large")

with col_left:
    q_prob_str = (
        f"{result['quantum_simulation_calibrated_probability']:.2%}"
        if result["quantum_simulation_calibrated_probability"] is not None
        else "Unavailable (Fallback)"
    )
    disagreement_str = (
        f"{result['probability_disagreement']:.4f}"
        if result["probability_disagreement"] is not None
        else "N/A"
    )
    disagreement_flag = "Yes (>= 0.25)" if result["high_disagreement"] else "No"

    st.markdown(
        f"""
        <div class="nb-card">
            <div class="nb-card-title">Model Breakdown &amp; Triage Trace</div>
            <div style="margin-bottom: 0.85rem; display: flex; gap: 0.55rem; flex-wrap: wrap;">
                <span class="nb-sticker {status_badge_cls} nb-tilt-left">{html.escape(result['predicted_label'])}</span>
                <span class="nb-sticker {mode_badge_cls}">{html.escape(mode_label)}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Input Amount</span>
                <span class="nb-row-value">${tx_input['Amount']:,.2f}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">XGBoost Calibrated Probability</span>
                <span class="nb-row-value">{result['xgb_calibrated_probability']:.2%}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Quantum Simulation Calibrated Probability</span>
                <span class="nb-row-value">{html.escape(q_prob_str)}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Disagreement |XGB − Quantum Sim|</span>
                <span class="nb-row-value">{html.escape(disagreement_str)}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">High Disagreement Flag</span>
                <span class="nb-row-value">{html.escape(disagreement_flag)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["used_fallback"]:
        st.warning(result["status_note"])
    else:
        st.success(result["status_note"])

with col_right:
    labels = ["Final Combined", "XGBoost Calibrated"]
    values = [
        result["final_probability"] * 100.0,
        result["xgb_calibrated_probability"] * 100.0,
    ]
    colors = ["#F97316" if is_flagged else "#10B981", "#1E3A4C"]

    if result["quantum_simulation_calibrated_probability"] is not None:
        labels.append("Quantum Simulation")
        values.append(result["quantum_simulation_calibrated_probability"] * 100.0)
        colors.append("#A3E635")

    fig = go.Figure(
        go.Bar(
            x=values[::-1],
            y=labels[::-1],
            orientation="h",
            marker=dict(color=colors[::-1], line=dict(color="#161616", width=2)),
            text=[f"{v:.1f}%" for v in values[::-1]],
            textposition="outside",
            textfont=dict(color="#161616", size=12, family="Inter, sans-serif"),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=50,
        line_dash="dash",
        line_color="#161616",
        line_width=2,
        annotation_text="50% THRESHOLD",
        annotation_position="top right",
        annotation_bgcolor="#FACC15",
        annotation_bordercolor="#161616",
        annotation_borderwidth=1.5,
        annotation_font=dict(color="#161616", size=11),
    )
    fig.update_layout(
        title=dict(
            text=f"PROBABILITY COMPARISON — {result['tx_id']} (STUB)",
            font=dict(size=15, color="#161616", family="Inter, sans-serif"),
            x=0,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFDF9",
        font=dict(color="#161616", family="Inter, sans-serif"),
        height=310,
        margin=dict(l=16, r=52, t=52, b=28),
        xaxis=dict(
            title="Calibrated Fraud Probability (%)",
            range=[0, 114],
            gridcolor="rgba(22,22,22,0.12)",
            showline=True,
            mirror=True,
            linecolor="#161616",
            linewidth=2,
            zeroline=False,
            ticksuffix="%",
            tickfont=dict(color="#161616"),
            title_font=dict(color="#161616"),
        ),
        yaxis=dict(
            title=None,
            showline=True,
            mirror=True,
            linecolor="#161616",
            linewidth=2,
            gridcolor="rgba(0,0,0,0)",
            tickfont=dict(color="#161616"),
        ),
        showlegend=False,
    )
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")

st.caption(
    "Note: Quantum outputs come from a classical quantum simulation (not real quantum hardware). "
    "This view uses clearly labeled stub transaction inputs until live pipeline artifacts are wired."
)
=======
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
>>>>>>> origin/main
