import json
from pathlib import Path
import streamlit as st

REPORTS = Path("artifacts/reports")


def load_report(name: str):
    path = REPORTS / name
    if not path.exists():
        st.warning(
            f"`{name}` not found yet. Run the training/evaluation scripts "
            "to generate it. Nothing is shown rather than fake numbers."
        )
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def stub_banner():
    st.info("Showing STUB / sample data. Not real results.")
