import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui_helpers import stub_banner

EXPLAINABILITY_DISCLAIMER = (
    "SHAP values explain XGBoost log-odds (margin) only—not the quantum "
    "simulation—and are not proof of real-world causation."
)


def _get_stub_explanation(tx_id: str) -> dict:
    """Clearly labeled stub sample used only when real model/artifacts are absent."""
    samples = {
        "TX_001": {
            "probability": 0.84,
            "top_features": [
                {"feature": "V14", "value": -4.12, "shap_value_log_odds": 1.65, "direction": "toward fraud"},
                {"feature": "V4", "value": 3.45, "shap_value_log_odds": 0.92, "direction": "toward fraud"},
                {"feature": "V12", "value": -2.80, "shap_value_log_odds": 0.54, "direction": "toward fraud"},
                {"feature": "Amount", "value": 149.00, "shap_value_log_odds": -0.21, "direction": "away from fraud"},
            ],
        },
        "TX_002": {
            "probability": 0.06,
            "top_features": [
                {"feature": "V14", "value": 0.35, "shap_value_log_odds": -1.10, "direction": "away from fraud"},
                {"feature": "V10", "value": 0.42, "shap_value_log_odds": -0.68, "direction": "away from fraud"},
                {"feature": "V3", "value": 0.18, "shap_value_log_odds": -0.35, "direction": "away from fraud"},
                {"feature": "V2", "value": -0.12, "shap_value_log_odds": 0.12, "direction": "toward fraud"},
            ],
        },
    }
    chosen = samples.get(tx_id, samples["TX_001"])
    return {
        "tx_id": tx_id,
        "probability": chosen["probability"],
        "output_space": "log-odds (margin)",
        "top_features": chosen["top_features"],
    }


def _get_stub_global_df() -> pd.DataFrame:
    """Clearly labeled stub global importance table using V1-V28 feature names."""
    return pd.DataFrame(
        [
            {"feature": "V14", "mean_abs_shap_log_odds": 1.42},
            {"feature": "V4", "mean_abs_shap_log_odds": 0.88},
            {"feature": "V12", "mean_abs_shap_log_odds": 0.71},
            {"feature": "V10", "mean_abs_shap_log_odds": 0.63},
            {"feature": "V3", "mean_abs_shap_log_odds": 0.44},
        ]
    )


st.title("Explainability (SHAP — XGBoost Only)")
st.info(EXPLAINABILITY_DISCLAIMER)
stub_banner()

tx_id = st.selectbox("Select a transaction", ["TX_001", "TX_002"])
top_k = st.slider("Number of top features to display", min_value=3, max_value=5, value=4)

tx_data = _get_stub_explanation(tx_id)
shown_features = tx_data["top_features"][:top_k]

col1, col2, col3 = st.columns(3)
col1.metric("Transaction ID", tx_data["tx_id"])
col2.metric("XGBoost Probability", f"{tx_data['probability']:.2%}")
col3.metric("SHAP Output Space", tx_data["output_space"])

tx_df = pd.DataFrame(shown_features)
st.subheader("Top Features for This Transaction")
st.dataframe(tx_df, use_container_width=True)

fig_local = px.bar(
    tx_df,
    x="shap_value_log_odds",
    y="feature",
    color="direction",
    orientation="h",
    title=f"Local SHAP Contributions ({tx_data['output_space']}) — {tx_id}",
)
st.plotly_chart(fig_local, use_container_width=True)
st.caption(
    "Plain-language note: Bars extending right push XGBoost's log-odds score toward fraud; "
    "bars extending left push away from fraud. This reflects XGBoost only—not the quantum "
    "simulation—and does not prove real-world causation."
)

st.subheader("Global Feature Importance (XGBoost)")
global_df = _get_stub_global_df()
fig_global = px.bar(
    global_df,
    x="mean_abs_shap_log_odds",
    y="feature",
    orientation="h",
    title="Mean |SHAP| Importance (log-odds) Across Sample Rows",
)
st.plotly_chart(fig_global, use_container_width=True)
st.caption(
    "Plain-language note: Higher average |SHAP| values mean a feature had a larger typical "
    "effect on XGBoost's log-odds output across the sample rows shown. Feature names remain "
    "V1–V28 without guessing hidden meanings, and this does not prove causation."
)
