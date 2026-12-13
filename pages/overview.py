<<<<<<< HEAD
<<<<<<< HEAD
﻿import streamlit as st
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
=======
=======
>>>>>>> f82a5ee2b39636102ffdd9e6837d886e29d09f41
from pathlib import Path
import joblib
import streamlit as st
st.title("Paradox — Stage-1 Overview")

oof_path = Path("artifacts/oof_stage1.joblib")
if oof_path.exists():
    oof_df = joblib.load(oof_path)
    st.metric("OOF Rows", len(oof_df))
    st.dataframe(oof_df.head(20), use_container_width=True)
else:
    st.info("Run python scripts/train.py --mode quick to generate OOF artifacts.")
<<<<<<< HEAD
>>>>>>> origin/main
=======
>>>>>>> f82a5ee2b39636102ffdd9e6837d886e29d09f41
