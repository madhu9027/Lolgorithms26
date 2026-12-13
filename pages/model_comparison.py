"""Model Comparison page for Paradox (classical XGBoost vs. classical quantum simulation)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DISAGREEMENT_THRESHOLD, QUANTUM_LABEL, ROUTING_CAPACITY
from src.pipeline.predictor import predict_batch
from src.routing.adaptive_router import actual_routed_percentage
from src.ui_helpers import stub_banner

MODEL_COMPARISON_DISCLAIMER = (
    "Quantum comparison metrics come from a classical quantum simulation (not real quantum hardware). "
    "SHAP explanations elsewhere in Paradox cover XGBoost log-odds (margin) only and are not proof of real-world causation."
)

STUB_SAMPLE_BATCH: list[tuple[str, float, float]] = [
    ("STUB_TX_01", 0.08, 0.10),
    ("STUB_TX_02", 0.49, 0.84),
    ("STUB_TX_03", 0.52, 0.18),
    ("STUB_TX_04", 0.91, 0.88),
    ("STUB_TX_05", 0.45, 0.72),
    ("STUB_TX_06", 0.15, 0.14),
    ("STUB_TX_07", 0.61, 0.59),
    ("STUB_TX_08", 0.38, 0.79),
]

VARIANT_LABELS = {
    "stage1_baseline": "XGBoost Stage-1 (Classical)",
    "none": "HQNN Sim (none / 0 CNOTs)",
    "all_to_all": "HQNN Sim (all_to_all / 15 CNOTs)",
    "correlation": "HQNN Sim (correlation / 5 CNOTs)",
}


def _load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


st.markdown(
    """
    <div class="nb-hero">
        <div class="nb-hero-badges">
            <span class="nb-sticker nb-lime nb-tilt-left">XGBoost vs. Quantum Simulation</span>
            <span class="nb-sticker nb-yellow nb-tilt-right">Classical Simulator Only</span>
            <span class="nb-sticker nb-teal">No Invented Dataset Metrics</span>
        </div>
        <div class="nb-hero-title">⚖️ Model Comparison</div>
        <p class="nb-hero-sub">
            Side-by-side comparison of <b>Stage-1 XGBoost</b> and <b>HQNN quantum simulation</b> variants
            (classical simulator, not real quantum hardware), plus an interactive
            <b>STUB / SAMPLE DATA</b> routing and disagreement sandbox.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(MODEL_COMPARISON_DISCLAIMER)

dataset_stats = _load_json_if_exists("artifacts/dataset_stats.json")
val_report = _load_json_if_exists("artifacts/reports/quantum_validation_full.json")

if dataset_stats is None:
    st.warning(
        "`artifacts/dataset_stats.json` not found yet. Full-dataset summary metrics are NOT GENERATED "
        "and are never invented."
    )
    stub_banner()

if val_report is not None and isinstance(val_report.get("metrics"), list):
    metrics_rows = val_report["metrics"]
    df_val = pd.DataFrame(metrics_rows)
    df_val["Model Variant"] = df_val["variant"].map(
        lambda v: VARIANT_LABELS.get(str(v), str(v))
    )

    best_pr_row = max(metrics_rows, key=lambda r: float(r.get("pr_auc", 0.0)))
    best_q_rows = [r for r in metrics_rows if r.get("variant") != "stage1_baseline"]
    best_q_row = max(best_q_rows, key=lambda r: float(r.get("pr_auc", 0.0))) if best_q_rows else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Evaluation Scope",
        "ROUTED VAL ONLY",
        f"final_test_used: {val_report.get('final_test_used', False)}",
    )
    k2.metric(
        "Validation Sample",
        f"{int(val_report.get('validation_rows', 0)):,} rows",
        f"{int(val_report.get('validation_fraud', 0))} fraud cases",
    )
    k3.metric(
        "Top Variant (PR-AUC)",
        f"{float(best_pr_row['pr_auc']):.4f}",
        VARIANT_LABELS.get(best_pr_row["variant"], best_pr_row["variant"]),
    )
    k4.metric(
        "Top Quantum Sim (PR-AUC)",
        f"{float(best_q_row['pr_auc']):.4f}" if best_q_row else "N/A",
        VARIANT_LABELS.get(best_q_row["variant"], best_q_row["variant"]) if best_q_row else "",
    )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    chart_col, table_col = st.columns([1.2, 1.15], gap="large")
    with chart_col:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="PR-AUC",
                x=df_val["Model Variant"],
                y=df_val["pr_auc"],
                marker=dict(color="#1E3A4C", line=dict(color="#161616", width=2)),
                text=[f"{v:.3f}" for v in df_val["pr_auc"]],
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Recall @ 90% Prec",
                x=df_val["Model Variant"],
                y=df_val["recall_at_90_percent_precision"],
                marker=dict(color="#F97316", line=dict(color="#161616", width=2)),
                text=[f"{v:.3f}" for v in df_val["recall_at_90_percent_precision"]],
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Best Val F1",
                x=df_val["Model Variant"],
                y=df_val["f1_at_best_validation_threshold"],
                marker=dict(color="#A3E635", line=dict(color="#161616", width=2)),
                text=[f"{v:.3f}" for v in df_val["f1_at_best_validation_threshold"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            barmode="group",
            title=dict(
                text="ROUTED VALIDATION COMPARISON (NOT FINAL TEST SET)",
                font=dict(size=15, color="#161616", family="Inter, sans-serif"),
                x=0,
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFDF9",
            font=dict(color="#161616", family="Inter, sans-serif"),
            height=355,
            margin=dict(l=16, r=24, t=58, b=42),
            yaxis=dict(
                title="Score (0.0 to 1.0)",
                range=[0, 1.08],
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

    with table_col:
        with st.container(border=True):
            st.markdown(
                '<div class="nb-card-title">Routed Validation Metrics (Read-Only Artifact)</div>',
                unsafe_allow_html=True,
            )
            display_df = pd.DataFrame(
                {
                    "Model Variant": df_val["Model Variant"],
                    "PR-AUC": df_val["pr_auc"].map(lambda v: round(float(v), 4)),
                    "Recall@90%Prec": df_val["recall_at_90_percent_precision"].map(
                        lambda v: round(float(v), 4)
                    ),
                    "F1 (Best Val)": df_val["f1_at_best_validation_threshold"].map(
                        lambda v: round(float(v), 4)
                    ),
                    "Brier Score": df_val["brier_score"].map(lambda v: round(float(v), 4)),
                    "Source": df_val["probability_source"],
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)
            st.caption(
                f"Loaded from `artifacts/reports/quantum_validation_full.json` | "
                f"evaluation_rows = `{val_report.get('evaluation_rows', 'routed_validation_only')}` | "
                f"routing_capacity = {float(val_report.get('routing_capacity', ROUTING_CAPACITY)):.2f} | "
                f"final_test_used = `{val_report.get('final_test_used', False)}`."
            )
else:
    st.warning(
        "`artifacts/reports/quantum_validation_full.json` not found. "
        "Validation comparison metrics are NOT GENERATED; showing STUB / SAMPLE DATA sandbox only."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Evaluation Scope", "STUB / SAMPLE")
    k2.metric("Validation Report", "NOT GENERATED")
    k3.metric("Top PR-AUC", "NOT GENERATED")
    k4.metric("Quantum Stage", "SIMULATION")

st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    st.markdown(
        '<div class="nb-card-title">STUB / SAMPLE DATA: Classical vs. Quantum Simulation Routing Sandbox</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "STUB / SAMPLE DATA: Interactive batch comparison on 8 synthetic sample probabilities "
        "(not real ULB transactions or trained model predictions)."
    )

    sandbox_capacity = st.slider(
        f"STUB {QUANTUM_LABEL.title()} Routing Capacity",
        min_value=0.0,
        max_value=0.50,
        value=float(ROUTING_CAPACITY),
        step=0.01,
    )

    stub_lookup = {tx_id: q_prob for tx_id, _, q_prob in STUB_SAMPLE_BATCH}
    stub_items = [(tx_id, c_prob) for tx_id, c_prob, _ in STUB_SAMPLE_BATCH]

    def _stub_hqnn_fn(tx_id: str, _classical_prob: float) -> tuple[float, bool]:
        return stub_lookup[tx_id], True

    results = predict_batch(stub_items, capacity=sandbox_capacity, hqnn_fn=_stub_hqnn_fn)
    routed_flags = [res.routed_to_quantum for res in results]
    routed_count = sum(1 for flag in routed_flags if flag)
    routed_pct = actual_routed_percentage(routed_flags)
    flagged_disagreements = sum(1 for res in results if res.disagreement_flagged is True)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("STUB Batch Size", str(len(results)))
    s2.metric("Routed to Quantum Sim", f"{routed_count} ({routed_pct:.1f}%)")
    s3.metric(f"Disagreement > {DISAGREEMENT_THRESHOLD:.2f}", str(flagged_disagreements))
    s4.metric("Execution Mode", "STUB / SAMPLE")

    sandbox_df = pd.DataFrame(
        [
            {
                "Transaction (STUB)": res.transaction_id,
                "XGBoost Prob (STUB)": round(res.fraud_probability, 4),
                "Uncertainty": round(res.uncertainty, 4),
                "Routed to Quantum Sim": res.routed_to_quantum,
                "Quantum Sim Prob (STUB)": (
                    f"{res.hqnn_probability:.4f}"
                    if res.hqnn_probability is not None
                    else "Not evaluated"
                ),
                "|XGB - Quantum Sim|": (
                    f"{res.disagreement_score:.4f}"
                    if res.disagreement_score is not None
                    else "Not evaluated"
                ),
                "Disagreement Flagged": (
                    ("Yes" if res.disagreement_flagged else "No")
                    if res.disagreement_flagged is not None
                    else "Not evaluated"
                ),
                "Recommendation": res.review_recommendation,
            }
            for res in results
        ]
    )
    st.dataframe(sandbox_df, width="stretch", hide_index=True)
    st.caption(
        "Disagreement does not mean the quantum simulation model is right. "
        "SHAP explanations cover XGBoost log-odds (margin) only and do not prove real-world causation."
    )
