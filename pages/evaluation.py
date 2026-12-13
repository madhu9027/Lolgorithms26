"""Evaluation & Financials page for Paradox (read-only validation + STUB cost explorer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import QUANTUM_LABEL, ROUTING_CAPACITY
from src.pipeline.predictor import predict_batch
from src.routing.adaptive_router import actual_routed_percentage
from src.ui_helpers import stub_banner

EVALUATION_DISCLAIMER = (
    "Quantum outputs and metrics shown here come from a classical quantum simulation "
    "(not real quantum hardware). SHAP explanations elsewhere in Paradox cover XGBoost "
    "log-odds (margin) only and are not proof of real-world causation."
)

VARIANT_LABELS = {
    "stage1_baseline": "XGBoost Stage-1 (Classical)",
    "none": "HQNN Sim (none / 0 CNOTs)",
    "all_to_all": "HQNN Sim (all_to_all / 15 CNOTs)",
    "correlation": "HQNN Sim (correlation / 5 CNOTs)",
}

CALIBRATOR_PATHS = [
    ("none", "artifacts/models/hqnn_none_full_calibrator.json"),
    ("all_to_all", "artifacts/models/hqnn_all_to_all_full_calibrator.json"),
    ("correlation", "artifacts/models/hqnn_correlation_full_calibrator.json"),
]


def _load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


st.markdown(
    """
    <div class="nb-hero">
        <div class="nb-hero-badges">
            <span class="nb-sticker nb-emerald nb-tilt-left">Routed Validation Only</span>
            <span class="nb-sticker nb-yellow nb-tilt-right">Classical Quantum Simulation</span>
            <span class="nb-sticker nb-orange">No Invented Financials</span>
        </div>
        <div class="nb-hero-title">📈 Evaluation &amp; Financials</div>
        <p class="nb-hero-sub">
            Read-only inspection of <b>routed validation</b> calibration &amp; threshold metrics
            (with held-out test untouched, <code>final_test_used: False</code>) alongside a clearly labeled
            <b>STUB / SAMPLE DATA</b> triage cost-sensitivity calculator.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(EVALUATION_DISCLAIMER)

dataset_stats = _load_json_if_exists("artifacts/dataset_stats.json") or _load_json_if_exists(
    "artifacts/reports/dataset_stats.json"
)
val_report = _load_json_if_exists("artifacts/reports/quantum_validation_full.json")

if dataset_stats is None:
    st.warning(
        "`artifacts/dataset_stats.json` is missing. Real full-dataset metrics and real financial "
        "dollar totals are NOT GENERATED and are never invented."
    )
    stub_banner()

if val_report is not None and isinstance(val_report.get("metrics"), list):
    metrics_rows = val_report["metrics"]
    df_val = pd.DataFrame(metrics_rows)
    df_val["Model Variant"] = df_val["variant"].map(
        lambda v: VARIANT_LABELS.get(str(v), str(v))
    )
    stage1_row = next(
        (r for r in metrics_rows if r.get("variant") == "stage1_baseline"),
        metrics_rows[0],
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Evaluation Scope",
        "ROUTED VAL ONLY",
        f"final_test_used = {val_report.get('final_test_used', False)}",
    )
    k2.metric(
        "Real Dataset Financials",
        "NOT GENERATED",
        "artifacts/dataset_stats.json missing" if dataset_stats is None else "Stats loaded",
    )
    k3.metric(
        "Stage-1 Recall @ 90% Prec",
        f"{float(stage1_row['recall_at_90_percent_precision']):.2%}",
        f"Threshold = {float(stage1_row['threshold_for_90pct_precision']):.4f}",
    )
    k4.metric(
        "Stage-1 Brier Score",
        f"{float(stage1_row['brier_score']):.4f}",
        f"Routed capacity = {float(val_report.get('routing_capacity', ROUTING_CAPACITY)):.0%}",
    )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.2, 1.15], gap="large")
    with left_col:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Best-Val Threshold",
                x=df_val["Model Variant"],
                y=df_val["best_validation_threshold"],
                marker=dict(color="#1E3A4C", line=dict(color="#161616", width=2)),
                text=[f"{float(v):.3f}" for v in df_val["best_validation_threshold"]],
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Threshold @ 90% Prec",
                x=df_val["Model Variant"],
                y=df_val["threshold_for_90pct_precision"],
                marker=dict(color="#FACC15", line=dict(color="#161616", width=2)),
                text=[f"{float(v):.3f}" for v in df_val["threshold_for_90pct_precision"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            barmode="group",
            title=dict(
                text="OPERATING THRESHOLDS — ROUTED VALIDATION ONLY",
                font=dict(size=15, color="#161616", family="Inter, sans-serif"),
                x=0,
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFDF9",
            font=dict(color="#161616", family="Inter, sans-serif"),
            height=340,
            margin=dict(l=16, r=24, t=58, b=42),
            yaxis=dict(
                title="Probability Threshold",
                range=[0, 1.12],
                gridcolor="rgba(22,22,22,0.12)",
                showline=True,
                mirror=True,
                linecolor="#161616",
                linewidth=2,
                zeroline=False,
                tickfont=dict(color="#161616"),
                title_font=dict(color="#161616"),
            ),
            xaxis=dict(
                title=None,
                showline=True,
                mirror=True,
                linecolor="#161616",
                linewidth=2,
                gridcolor="rgba(0,0,0,0)",
                tickfont=dict(color="#161616"),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color="#161616"),
            ),
        )
        with st.container(border=True):
            st.plotly_chart(fig, width="stretch")

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="nb-card-title">Validation Threshold &amp; Calibration Summary (Read-Only)</div>',
                unsafe_allow_html=True,
            )
            thresh_df = pd.DataFrame(
                {
                    "Variant": df_val["Model Variant"],
                    "Recall@90%Prec": df_val["recall_at_90_percent_precision"].map(
                        lambda v: round(float(v), 4)
                    ),
                    "Achieved Prec": df_val["precision_at_threshold_for_90pct_precision"].map(
                        lambda v: round(float(v), 4)
                    ),
                    "90%-Prec Thresh": df_val["threshold_for_90pct_precision"].map(
                        lambda v: round(float(v), 4)
                    ),
                    "Best-F1 Thresh": df_val["best_validation_threshold"].map(
                        lambda v: round(float(v), 4)
                    ),
                    "Brier": df_val["brier_score"].map(lambda v: round(float(v), 4)),
                }
            )
            st.dataframe(thresh_df, width="stretch", hide_index=True)
            st.caption(
                f"Source: `artifacts/reports/quantum_validation_full.json` | "
                f"evaluation_rows = `{val_report.get('evaluation_rows', 'routed_validation_only')}` | "
                f"routed_rows = {int(val_report.get('routed_rows', 0)):,} | "
                f"validation_rows = {int(val_report.get('validation_rows', 0)):,} | "
                f"final_test_used = `{val_report.get('final_test_used', False)}`."
            )
else:
    st.warning(
        "`artifacts/reports/quantum_validation_full.json` not found. "
        "Validation evaluation metrics are NOT GENERATED."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Evaluation Scope", "NOT GENERATED")
    k2.metric("Real Dataset Financials", "NOT GENERATED")
    k3.metric("Validation Report", "MISSING")
    k4.metric("Quantum Stage", "SIMULATION")

calibrator_rows: list[dict[str, Any]] = []
for variant_name, cal_path in CALIBRATOR_PATHS:
    cal_data = _load_json_if_exists(cal_path)
    if cal_data is not None:
        calibrator_rows.append(
            {
                "Variant": VARIANT_LABELS.get(variant_name, variant_name),
                "Method": str(cal_data.get("method", "platt_scaling")),
                "Val Only": bool(cal_data.get("fitted_on_validation_only", False)),
                "Val Samples": int(cal_data.get("n_val_samples", 0)),
                "Coef": round(float(cal_data.get("coef", 0.0)), 4),
                "Intercept": round(float(cal_data.get("intercept", 0.0)), 4),
                "Epochs": int(cal_data.get("metadata", {}).get("epochs_used", 0)),
            }
        )

if calibrator_rows:
    with st.container(border=True):
        st.markdown(
            '<div class="nb-card-title">Validation-Fitted Platt Calibrators (Classical Quantum Simulation)</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame(calibrator_rows), width="stretch", hide_index=True)
        st.caption(
            "All HQNN Platt calibrators were fitted strictly on routed validation rows "
            "(not final test labels) and apply to classical quantum simulation logits only."
        )

st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    st.markdown(
        '<div class="nb-card-title">STUB / SAMPLE DATA: Triage Cost-Sensitivity Explorer</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "STUB / SAMPLE DATA: Hypothetical analyst-review vs. missed-fraud sensitivity on "
        "synthetic sample assumptions only (not real ULB transaction amounts or financial results)."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stub_batch_n = st.number_input(
            "STUB Sample Batch Size",
            min_value=10,
            max_value=5000,
            value=100,
            step=10,
        )
    with c2:
        stub_capacity = st.slider(
            f"STUB {QUANTUM_LABEL.title()} Capacity",
            min_value=0.0,
            max_value=0.20,
            value=float(ROUTING_CAPACITY),
            step=0.01,
        )
    with c3:
        stub_review_cost = st.number_input(
            "STUB Analyst Review Cost ($)",
            min_value=0.0,
            max_value=500.0,
            value=15.0,
            step=1.0,
        )
    with c4:
        stub_fraud_loss = st.number_input(
            "STUB Avg Fraud Loss ($)",
            min_value=0.0,
            max_value=5000.0,
            value=120.0,
            step=10.0,
        )

    stub_probs = [
        (f"STUB_TX_{i + 1:04d}", round(((i * 37) % 97) / 96.0, 4))
        for i in range(int(stub_batch_n))
    ]
    stub_results = predict_batch(stub_probs, capacity=stub_capacity)
    routed_flags = [res.routed_to_quantum for res in stub_results]
    routed_count = sum(1 for flag in routed_flags if flag)
    routed_pct = actual_routed_percentage(routed_flags)

    # Illustrative STUB workload cost (review cost on routed items vs. unrouted baseline exposure)
    est_review_spend = routed_count * float(stub_review_cost)
    full_review_spend = len(stub_results) * float(stub_review_cost)
    est_savings_vs_full_review = full_review_spend - est_review_spend
    max_possible_stub_exposure = routed_count * float(stub_fraud_loss)

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("STUB Routed Reviews", f"{routed_count} / {len(stub_results)}", f"{routed_pct:.1f}% routed")
    f2.metric("STUB Triage Review Spend", f"${est_review_spend:,.2f}", "Illustrative sample only")
    f3.metric("STUB vs. 100% Manual Review", f"${est_savings_vs_full_review:,.2f}", "Review budget saved (STUB)")
    f4.metric("STUB Routed Loss Ceiling", f"${max_possible_stub_exposure:,.2f}", f"@ ${stub_fraud_loss:,.0f}/tx (STUB)")

st.caption(
    "Disclaimers: Quantum diagnostics and routing evaluations use a classical quantum simulation "
    "(not real quantum hardware). SHAP explanations cover XGBoost log-odds (margin) only and do not "
    "prove real-world causation."
)
