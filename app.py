import numpy as np
import pandas as pd
import streamlit as st

from src.classical.xgboost_model import apply_calibrator, load_booster, load_calibrator, predict_raw_proba
from src.data.loader import load_dataset
from src.data.preprocessing import load_scaler, transform_with_scaler
from src.routing.adaptive_router import (
    DEFAULT_CAPACITY,
    MAX_CAPACITY,
    MIN_CAPACITY,
    actual_routed_percentage,
    load_router_config,
    route_batch,
    route_single_transaction,
)
from src.routing.uncertainty import compute_uncertainty

st.set_page_config(page_title="Stage-1 Fraud Detection & Adaptive Router", layout="wide")
st.title("Stage-1 Fraud Detection & Uncertainty Router")
st.caption("XGBoost core engine + Newton-Raphson sigmoid calibration + uncertainty-based routing")

@st.cache_resource
def get_artifacts():
    booster = load_booster("artifacts/models/xgb_stage1.ubj")
    calibrator = load_calibrator("artifacts/models/calibrator.joblib")
    scaler = load_scaler("artifacts/models/scaler_params.joblib")
    router_cfg = load_router_config("artifacts/models/router_config.joblib")
    return booster, calibrator, scaler, router_cfg

@st.cache_data
def get_data():
    df = load_dataset()
    oof_df = pd.read_csv("artifacts/oof_stage1.csv")
    return df, oof_df

booster, calibrator, scaler, router_cfg = get_artifacts()
df, oof_df = get_data()

threshold = float(router_cfg.get("single_tx_threshold", 0.00282))

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Transactions", f"{len(df):,}")
col2.metric("Fraud Rate", f"{(df['Class'].mean() * 100):.3f}%")
col3.metric("Mean OOF Prob", f"{oof_df['stage1_oof_prob'].mean():.6f}")
col4.metric("Single-Tx Uncertainty Threshold", f"{threshold:.6f}")

st.divider()

tab_batch, tab_single, tab_oof = st.tabs(["Batch Routing", "Single Transaction", "OOF Diagnostics"])

with tab_batch:
    st.subheader("Batch Uncertainty Routing")
    capacity = st.slider(
        "Batch Capacity (%)",
        min_value=int(MIN_CAPACITY * 100),
        max_value=int(MAX_CAPACITY * 100),
        value=int(DEFAULT_CAPACITY * 100),
        step=1,
    ) / 100.0
    sample_size = st.slider("Sample Rows to Score", min_value=50, max_value=2000, value=500, step=50)

    sample_df = df.sample(n=sample_size, random_state=42).copy()
    X_sample = transform_with_scaler(sample_df.drop(columns=["Class"]), scaler)
    raw_p = predict_raw_proba(booster, X_sample)
    cal_p = apply_calibrator(raw_p, calibrator)
    unc = compute_uncertainty(cal_p)

    routed_bools = route_batch(cal_p, capacity=capacity)
    routed_mask = np.asarray(routed_bools, dtype=bool)
    actual_pct = actual_routed_percentage(routed_bools)

    res_df = pd.DataFrame({
        "row_id": sample_df.index,
        "Actual_Class": sample_df["Class"].to_numpy(),
        "Raw_Prob": np.round(raw_p, 6),
        "Calibrated_Prob": np.round(cal_p, 6),
        "Uncertainty": np.round(unc, 6),
        "Routed_For_Review": routed_mask,
    })

    m1, m2, m3 = st.columns(3)
    m1.metric("Routed Count", f"{int(routed_mask.sum())} / {len(res_df)}")
    m2.metric("Actual Routed %", f"{actual_pct:.2f}%")
    m3.metric("Frauds Caught in Routed", f"{int(res_df.loc[routed_mask, 'Actual_Class'].sum())}")

    st.dataframe(res_df, use_container_width=True, hide_index=True)

with tab_single:
    st.subheader("Single-Transaction Router Check")
    row_choice = st.number_input("Dataset Row Index", min_value=0, max_value=len(df) - 1, value=0, step=1)
    row_df = df.iloc[[int(row_choice)]].copy()
    X_row = transform_with_scaler(row_df.drop(columns=["Class"]), scaler)
    s_raw = float(predict_raw_proba(booster, X_row)[0])
    s_cal = float(apply_calibrator([s_raw], calibrator)[0])
    decision = route_single_transaction(s_cal, threshold=threshold)

    c1, c2, c3 = st.columns(3)
    c1.metric("Calibrated Fraud Prob", f"{s_cal:.6f}")
    c2.metric("Uncertainty (U)", f"{decision['uncertainty']:.6f}")
    c3.metric("Route Decision", "ROUTE" if decision["routed"] else "PASS")
    st.info(f"Reason: {decision['reason']} (threshold = {decision['threshold']:.6f})")

with tab_oof:
    st.subheader("5-Fold Out-of-Fold Summary")
    oof_unc = compute_uncertainty(oof_df["stage1_oof_prob"].to_numpy())
    diag_df = oof_df.copy()
    diag_df["uncertainty"] = oof_unc
    fold_summary = diag_df.groupby("fold", as_index=False).agg(
        rows=("Class", "count"),
        frauds=("Class", "sum"),
        mean_oof_prob=("stage1_oof_prob", "mean"),
        mean_uncertainty=("uncertainty", "mean"),
    )
    st.dataframe(fold_summary, use_container_width=True, hide_index=True)
