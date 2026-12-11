import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.ui_helpers import stub_banner

WHAT_IF_DISCLAIMER = (
    "What-If Lab runs a local simulation on a copied row—it does not prove "
    "real-world causation, does not change model weights, and does not interpret "
    "anonymized V1–V28 features. Any quantum stage in Q-Triage runs as a classical "
    "quantum simulation (not real quantum hardware)."
)

SAMPLE_TRANSACTIONS = {
    "TX_001 (High-risk stub row)": {
        "tx_id": "TX_001",
        "Amount": 149.00,
        "V1": -1.35,
        "V2": 1.18,
        "V3": -1.04,
        "V4": 2.45,
        "V14": -3.85,
    },
    "TX_002 (Low-risk stub row)": {
        "tx_id": "TX_002",
        "Amount": 24.50,
        "V1": 0.42,
        "V2": -0.28,
        "V3": 0.65,
        "V4": -0.31,
        "V14": 0.25,
    },
}


def _stub_simulate_predict(row_dict: dict) -> dict:
    """Clearly labeled stub predictor used only until real pipeline is connected."""
    amount = float(row_dict["Amount"])
    v14 = float(row_dict["V14"])
    v4 = float(row_dict["V4"])
    v1 = float(row_dict["V1"])

    # Simple deterministic simulation formula for stub UI preview only
    raw_score = (-0.55 * v14) + (0.35 * v4) - (0.25 * v1) + (0.002 * amount) - 1.2
    prob = 1.0 / (1.0 + pow(2.718281828, -raw_score))
    prob = max(0.0, min(1.0, float(prob)))

    return {
        "tx_id": row_dict["tx_id"],
        "fraud_probability": prob,
        "predicted_label": "Flagged (Simulation)" if prob >= 0.5 else "Normal (Simulation)",
        "mode": "stub-simulation",
    }


st.markdown(
    """
    <div class="nb-hero">
        <div class="nb-hero-badges">
            <span class="nb-sticker nb-orange nb-tilt-left">Interactive Sandbox • Copy Only</span>
            <span class="nb-sticker nb-emerald nb-tilt-right">Non-Destructive Simulation</span>
        </div>
        <div class="nb-hero-title">🧪 What-If Lab (Simulation Only)</div>
        <p class="nb-hero-sub">
            Perturb allowed numeric inputs on an isolated copy to preview how a local stub simulation
            score shifts—without modifying data, changing model weights, or implying real-world causation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(WHAT_IF_DISCLAIMER)
stub_banner()

with st.container(border=True):
    st.markdown('<div class="nb-card-title">Select Stub Baseline</div>', unsafe_allow_html=True)
    sel_col, btn_col = st.columns([3.5, 1.2], vertical_alignment="bottom")
    with sel_col:
        selected_key = st.selectbox("Choose a sample transaction", list(SAMPLE_TRANSACTIONS.keys()))
    original_row = dict(SAMPLE_TRANSACTIONS[selected_key])

    if "what_if_edits" not in st.session_state or st.session_state.get("what_if_source") != selected_key:
        st.session_state["what_if_source"] = selected_key
        st.session_state["what_if_edits"] = {
            "Amount": float(original_row["Amount"]),
            "V14": float(original_row["V14"]),
            "V4": float(original_row["V4"]),
            "V1": float(original_row["V1"]),
        }

    with btn_col:
        if st.button("Reset to Original", width="stretch"):
            st.session_state["what_if_edits"] = {
                "Amount": float(original_row["Amount"]),
                "V14": float(original_row["V14"]),
                "V4": float(original_row["V4"]),
                "V1": float(original_row["V1"]),
            }
            st.rerun()

left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown(
            '<div class="nb-card-title">Edit Allowed Simulation Inputs (Non-Destructive Copy)</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            amount_val = st.number_input(
                "Amount (must be >= 0)",
                min_value=0.0,
                max_value=100000.0,
                value=float(st.session_state["what_if_edits"]["Amount"]),
                step=1.0,
                help=f"Original stub value: ${original_row['Amount']:.2f}",
            )
            v14_val = st.number_input(
                "V14",
                min_value=-50.0,
                max_value=50.0,
                value=float(st.session_state["what_if_edits"]["V14"]),
                step=0.1,
                help=f"Original stub value: {original_row['V14']:.2f}",
            )
        with c2:
            v4_val = st.number_input(
                "V4",
                min_value=-50.0,
                max_value=50.0,
                value=float(st.session_state["what_if_edits"]["V4"]),
                step=0.1,
                help=f"Original stub value: {original_row['V4']:.2f}",
            )
            v1_val = st.number_input(
                "V1",
                min_value=-50.0,
                max_value=50.0,
                value=float(st.session_state["what_if_edits"]["V1"]),
                step=0.1,
                help=f"Original stub value: {original_row['V1']:.2f}",
            )

if amount_val < 0:
    st.error("Transaction Amount must be 0 or greater.")
    st.stop()

# Build a fresh copy of the original row without mutating SAMPLE_TRANSACTIONS
simulated_row = dict(original_row)
simulated_row["Amount"] = float(amount_val)
simulated_row["V14"] = float(v14_val)
simulated_row["V4"] = float(v4_val)
simulated_row["V1"] = float(v1_val)

st.session_state["what_if_edits"] = {
    "Amount": simulated_row["Amount"],
    "V14": simulated_row["V14"],
    "V4": simulated_row["V4"],
    "V1": simulated_row["V1"],
}

before_res = _stub_simulate_predict(original_row)
after_res = _stub_simulate_predict(simulated_row)
prob_delta = after_res["fraud_probability"] - before_res["fraud_probability"]

with right_col:
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Original Probability",
        f"{before_res['fraud_probability']:.2%}",
        before_res["predicted_label"],
    )
    m2.metric(
        "Simulated Probability",
        f"{after_res['fraud_probability']:.2%}",
        f"{prob_delta:+.2%}",
        delta_color="inverse",
    )
    m3.metric("Simulated Status", after_res["predicted_label"])

    fig = go.Figure(
        go.Bar(
            x=["Original (Unchanged Copy)", "Simulated (Edited Copy)"],
            y=[before_res["fraud_probability"] * 100.0, after_res["fraud_probability"] * 100.0],
            marker=dict(
                color=[
                    "#1E3A4C",
                    "#F97316" if after_res["fraud_probability"] >= 0.5 else "#10B981",
                ],
                line=dict(color="#161616", width=2),
            ),
            text=[
                f"{before_res['fraud_probability']:.1%}",
                f"{after_res['fraud_probability']:.1%}",
            ],
            textposition="outside",
            textfont=dict(color="#161616", size=12, family="Inter, sans-serif"),
            width=0.45,
            hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=50,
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
            text=f"BEFORE VS. AFTER SIMULATION — {original_row['tx_id']} (STUB)",
            font=dict(size=15, color="#161616", family="Inter, sans-serif"),
            x=0,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFDF9",
        font=dict(color="#161616", family="Inter, sans-serif"),
        height=285,
        margin=dict(l=16, r=24, t=52, b=24),
        yaxis=dict(
            title="Simulated Probability (%)",
            range=[0, 116],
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
        xaxis=dict(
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

comparison_df = pd.DataFrame(
    [
        {
            "Version": "Original (Unchanged Copy)",
            **original_row,
            "Fraud Prob": round(before_res["fraud_probability"], 4),
        },
        {
            "Version": "Simulated (Edited Copy)",
            **simulated_row,
            "Fraud Prob": round(after_res["fraud_probability"], 4),
        },
    ]
)

with st.container(border=True):
    st.markdown('<div class="nb-card-title">Side-by-Side Row Comparison (In-Memory Stub Copies)</div>', unsafe_allow_html=True)
    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "Fraud Prob": st.column_config.NumberColumn("Simulated Fraud Prob", format="%.4f"),
        },
    )

st.caption(
    "Note: This compares two copies in memory only using a stub simulation formula. Changing a number "
    "in the What-If Lab does not alter the original row, does not update model weights, does not "
    "interpret anonymized V1–V28 features, and does not prove real-world causation. Q-Triage's quantum "
    "stage uses a classical quantum simulation (not real quantum hardware)."
)
