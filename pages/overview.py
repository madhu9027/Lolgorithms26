from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title="Stage-1 Overview", layout="wide")
st.title("Stage-1 Fraud Detection - Overview")

oof_path = Path("artifacts/oof_stage1.joblib")
if oof_path.exists():
    oof_df = joblib.load(oof_path)
    st.metric("OOF Rows", len(oof_df))
    st.dataframe(oof_df.head(20), use_container_width=True)
else:
    st.info("Run python scripts/train.py --mode quick to generate OOF artifacts.")
