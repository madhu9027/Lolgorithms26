import pandas as pd
import streamlit as st
from src.ui_helpers import stub_banner

WHAT_IF_DISCLAIMER = (
    "What-If Lab runs a local simulation on a copied row—it does not prove "
    "real-world causation, does not change model weights, and does not interpret "
    "anonymized V1–V28 features."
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


st.title("What-If Lab (Simulation Only)")
st.info(WHAT_IF_DISCLAIMER)
stub_banner()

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

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    if st.button("Reset to Original"):
        st.session_state["what_if_edits"] = {
            "Amount": float(original_row["Amount"]),
            "V14": float(original_row["V14"]),
            "V4": float(original_row["V4"]),
            "V1": float(original_row["V1"]),
        }
        st.rerun()

st.subheader("Edit Allowed Simulation Inputs (Non-Destructive Copy)")
c1, c2 = st.columns(2)
with c1:
    amount_val = st.number_input(
        "Amount (must be >= 0)",
        min_value=0.0,
        max_value=100000.0,
        value=float(st.session_state["what_if_edits"]["Amount"]),
        step=1.0,
    )
    v14_val = st.number_input(
        "V14",
        min_value=-50.0,
        max_value=50.0,
        value=float(st.session_state["what_if_edits"]["V14"]),
        step=0.1,
    )
with c2:
    v4_val = st.number_input(
        "V4",
        min_value=-50.0,
        max_value=50.0,
        value=float(st.session_state["what_if_edits"]["V4"]),
        step=0.1,
    )
    v1_val = st.number_input(
        "V1",
        min_value=-50.0,
        max_value=50.0,
        value=float(st.session_state["what_if_edits"]["V1"]),
        step=0.1,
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

st.subheader("Before vs. After Simulation")
m1, m2, m3 = st.columns(3)
m1.metric(
    "Original Fraud Probability",
    f"{before_res['fraud_probability']:.2%}",
    before_res["predicted_label"],
)
m2.metric(
    "Simulated Fraud Probability",
    f"{after_res['fraud_probability']:.2%}",
    f"{(after_res['fraud_probability'] - before_res['fraud_probability']):+.2%}",
)
m3.metric("Simulated Status", after_res["predicted_label"])

comparison_df = pd.DataFrame(
    [
        {"Version": "Original (Unchanged Copy)", **original_row, "Fraud Prob": round(before_res["fraud_probability"], 4)},
        {"Version": "Simulated (Edited Copy)", **simulated_row, "Fraud Prob": round(after_res["fraud_probability"], 4)},
    ]
)
st.dataframe(comparison_df, use_container_width=True)
st.caption(
    "Note: This compares two copies in memory only. Changing a number in the What-If Lab "
    "does not alter the original row or prove what happens in real-world transactions."
)
