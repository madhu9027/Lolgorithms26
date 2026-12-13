import numpy as np
import streamlit as st

from src.routing.adaptive_router import (
    DEFAULT_CAPACITY,
    MAX_CAPACITY,
    MIN_CAPACITY,
    predict_batch,
)

st.set_page_config(page_title="Adaptive Uncertainty Routing", layout="wide")
st.title("Adaptive Uncertainty Routing (0.02 - 0.05 Capacity)")

cap = st.slider("Batch Capacity", MIN_CAPACITY, MAX_CAPACITY, DEFAULT_CAPACITY, 0.01)
res = predict_batch(np.array([0.05, 0.5, 0.49, 0.9, 0.52, 0.1]), capacity=cap)
st.write(
    {
        "routed_count": res["routed_count"],
        "actual_pct": round(res["actual_pct"], 2),
        "routed_indices": res["routed_indices"],
    }
)
