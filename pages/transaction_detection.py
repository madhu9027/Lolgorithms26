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

st.title("Transaction Detection")
st.info(QUANTUM_SIMULATION_NOTE)
stub_banner()

choice = st.selectbox("Select a sample transaction", list(SAMPLE_TXS.keys()))
tx_input = dict(SAMPLE_TXS[choice])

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

c1, c2, c3 = st.columns(3)
c1.metric("Transaction ID", result["tx_id"])
c2.metric("Final Fraud Probability", f"{result['final_probability']:.2%}")
c3.metric("Predicted Status", result["predicted_label"])

st.write("**XGBoost Calibrated Probability:**", f"{result['xgb_calibrated_probability']:.2%}")
if result["quantum_simulation_calibrated_probability"] is not None:
    st.write(
        "**Quantum Simulation Calibrated Probability:**",
        f"{result['quantum_simulation_calibrated_probability']:.2%}",
    )
    st.write(
        "**Calibrated Probability Disagreement (|XGB - Quantum Sim|):**",
        f"{result['probability_disagreement']:.4f}",
    )
else:
    st.warning(result["status_note"])

st.caption(
    "Note: Quantum outputs use a classical quantum simulation (not real quantum hardware). "
    "This view uses clearly labeled stub transaction inputs until live pipeline artifacts are wired."
)
