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
