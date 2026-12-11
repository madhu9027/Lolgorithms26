import streamlit as st
from src.ui_helpers import load_report, stub_banner

st.title("Q-Triage: Credit Card Fraud Detection")
st.write(
    "Q-Triage uses XGBoost to score every transaction and sends only the "
    "most uncertain ones to a quantum model (run on a **quantum simulation**, "
    "not real hardware)."
)

stats = load_report("dataset_stats.json")
if stats is None:
    stub_banner()
    stats = {"total": 284807, "fraud": 492}  # clearly labelled stub

col1, col2, col3 = st.columns(3)
col1.metric("Transactions", f"{stats['total']:,}")
col2.metric("Fraud cases", f"{stats['fraud']:,}")
col3.metric("Fraud rate", f"{stats['fraud'] / stats['total']:.3%}")

st.subheader("Architecture")
st.write(
    "Ingest -> Gate (XGBoost) -> Bottleneck (uncertainty routing) -> "
    "Quantum Core -> Evaluate"
)
