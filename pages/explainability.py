import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui_helpers import stub_banner

EXPLAINABILITY_DISCLAIMER = (
    "SHAP values explain XGBoost log-odds (margin) only—not probability, not the quantum "
    "simulation (classical simulator, not real quantum hardware), and not proof of real-world causation."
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


st.markdown(
    """
    <div class="nb-hero">
        <div class="nb-hero-badges">
            <span class="nb-sticker nb-yellow nb-tilt-left">XGBoost Log-Odds (Margin) Only</span>
            <span class="nb-sticker nb-teal nb-tilt-right">Not Causation • Not Quantum Sim</span>
        </div>
        <div class="nb-hero-title">🧠 Explainability (SHAP — XGBoost Only)</div>
        <p class="nb-hero-sub">
            Local and global SHAP attributions framed strictly in <b>XGBoost log-odds (margin)</b>
            space—not probability, not the classical <b>quantum simulation</b>, and not proof of real-world causation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(EXPLAINABILITY_DISCLAIMER)
stub_banner()

with st.container(border=True):
    st.markdown('<div class="nb-card-title">Stub Inspection Controls</div>', unsafe_allow_html=True)
    c_sel, c_slider = st.columns([1.2, 1.8], gap="large")
    with c_sel:
        tx_id = st.selectbox("Select a stub transaction", ["TX_001", "TX_002"])
    with c_slider:
        top_k = st.slider("Number of top features to display", min_value=3, max_value=5, value=4)

tx_data = _get_stub_explanation(tx_id)
shown_features = tx_data["top_features"][:top_k]
tx_df = pd.DataFrame(shown_features)
net_displayed_log_odds = float(tx_df["shap_value_log_odds"].sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Transaction ID", tx_data["tx_id"])
col2.metric("XGBoost Reference (Stub)", f"{tx_data['probability']:.2%}")
col3.metric("SHAP Output Space", tx_data["output_space"])
col4.metric("Shown Sum (log-odds)", f"{net_displayed_log_odds:+.2f}")

st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

chart_df = tx_df.copy()
chart_df["abs_shap"] = chart_df["shap_value_log_odds"].abs()
chart_df = chart_df.sort_values("abs_shap", ascending=True)

fig_local = px.bar(
    chart_df,
    x="shap_value_log_odds",
    y="feature",
    color="direction",
    orientation="h",
    text=chart_df["shap_value_log_odds"].map(lambda v: f"{v:+.2f}"),
    color_discrete_map={
        "toward fraud": "#F97316",
        "away from fraud": "#1E3A4C",
    },
    title=f"LOCAL SHAP CONTRIBUTIONS ({tx_data['output_space'].upper()}) — {tx_id} (STUB)",
)
fig_local.add_vline(x=0, line_color="#161616", line_width=2)
fig_local.update_traces(
    marker_line_color="#161616",
    marker_line_width=1.8,
    textposition="outside",
    textfont=dict(color="#161616", size=12, family="Inter, sans-serif"),
    hovertemplate="Feature: %{y}<br>SHAP (log-odds): %{x:+.3f}<extra></extra>",
)
max_abs = max(float(chart_df["abs_shap"].max()), 0.5)
fig_local.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFDF9",
    font=dict(color="#161616", family="Inter, sans-serif"),
    title=dict(font=dict(size=15, color="#161616"), x=0),
    height=340,
    margin=dict(l=16, r=42, t=58, b=28),
    xaxis=dict(
        title="SHAP Value — XGBoost log-odds (margin)",
        range=[-(max_abs * 1.32), max_abs * 1.32],
        gridcolor="rgba(22,22,22,0.12)",
        showline=True,
        mirror=True,
        linecolor="#161616",
        linewidth=2,
        zeroline=False,
        tickfont=dict(color="#161616"),
        title_font=dict(color="#161616"),
    ),
    yaxis=dict(
        title=None,
        showline=True,
        mirror=True,
        linecolor="#161616",
        linewidth=2,
        gridcolor="rgba(0,0,0,0)",
        tickfont=dict(color="#161616"),
    ),
    legend=dict(
        title=None,
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        font=dict(color="#161616"),
    ),
)

local_col, table_col = st.columns([1.35, 1.0], gap="large")
with local_col:
    with st.container(border=True):
        st.plotly_chart(fig_local, width="stretch")

with table_col:
    with st.container(border=True):
        st.markdown('<div class="nb-card-title">Top Features for This Transaction (Stub)</div>', unsafe_allow_html=True)
        st.dataframe(
            tx_df,
            width="stretch",
            hide_index=True,
            column_config={
                "feature": st.column_config.TextColumn("Feature"),
                "value": st.column_config.NumberColumn("Feature Value", format="%.2f"),
                "shap_value_log_odds": st.column_config.NumberColumn("SHAP (log-odds)", format="%+.2f"),
                "direction": st.column_config.TextColumn("Margin Direction"),
            },
        )
        st.caption(
            "Positive values push XGBoost's log-odds (margin) toward fraud; negative values push away from fraud."
        )

st.caption(
    "Plain-language note: Bars extending right push XGBoost's log-odds (margin) score toward fraud; "
    "bars extending left push away from fraud. This explains XGBoost log-odds only—not probability, "
    "not the quantum simulation (classical simulator), and does not prove real-world causation."
)

st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

global_df = _get_stub_global_df().sort_values("mean_abs_shap_log_odds", ascending=True)
fig_global = px.bar(
    global_df,
    x="mean_abs_shap_log_odds",
    y="feature",
    orientation="h",
    text=global_df["mean_abs_shap_log_odds"].map(lambda v: f"{v:.2f}"),
    title="GLOBAL FEATURE IMPORTANCE — MEAN |SHAP| IN XGBOOST LOG-ODDS (STUB SAMPLE ROWS)",
)
fig_global.update_traces(
    marker_color="#A3E635",
    marker_line_color="#161616",
    marker_line_width=1.8,
    textposition="outside",
    textfont=dict(color="#161616", size=12, family="Inter, sans-serif"),
    hovertemplate="Feature: %{y}<br>Mean |SHAP| (log-odds): %{x:.3f}<extra></extra>",
)
fig_global.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFDF9",
    font=dict(color="#161616", family="Inter, sans-serif"),
    title=dict(font=dict(size=15, color="#161616"), x=0),
    height=320,
    margin=dict(l=16, r=42, t=54, b=28),
    xaxis=dict(
        title="Mean |SHAP| — XGBoost log-odds (margin)",
        range=[0, float(global_df["mean_abs_shap_log_odds"].max()) * 1.22],
        gridcolor="rgba(22,22,22,0.12)",
        showline=True,
        mirror=True,
        linecolor="#161616",
        linewidth=2,
        zeroline=False,
        tickfont=dict(color="#161616"),
        title_font=dict(color="#161616"),
    ),
    yaxis=dict(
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
    st.plotly_chart(fig_global, width="stretch")

st.caption(
    "Plain-language note: Higher average |SHAP| values mean a feature had a larger typical "
    "effect on XGBoost's log-odds (margin) output across the stub sample rows shown—not probability "
    "and not the quantum simulation. Feature names remain V1–V28 without guessing hidden meanings, "
    "and this does not prove real-world causation."
)
