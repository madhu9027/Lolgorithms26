import streamlit as st

st.set_page_config(page_title="Q-Triage", layout="wide")

pages = [
    st.Page("pages/overview.py", title="Overview"),
    st.Page("pages/transaction_detection.py", title="Transaction Detection"),
    st.Page("pages/adaptive_routing.py", title="Adaptive Routing"),
    st.Page("pages/explainability.py", title="Explainability"),
    st.Page("pages/what_if_lab.py", title="What-If Lab"),
    st.Page("pages/quantum_diagnostics.py", title="Quantum Diagnostics"),
    st.Page("pages/model_comparison.py", title="Model Comparison"),
    st.Page("pages/evaluation.py", title="Evaluation & Financials"),
]

st.navigation(pages).run()
