"""Quantum Diagnostics page for Paradox (classical quantum simulation only)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import QUANTUM_LABEL
from src.ui_helpers import stub_banner

NUM_QUBITS = 6
NUM_LAYERS = 2
TRAINABLE_PARAMS_PER_QUBIT_PER_LAYER = 2
VALID_ENTANGLEMENT_CONFIGS = ("none", "all_to_all", "correlation")
SYNTHETIC_DEV_CORRELATION_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (3, 4),
    (4, 5),
)

QUANTUM_DIAGNOSTICS_DISCLAIMER = (
    "All quantum circuits and metrics on this page execute on a classical quantum simulation "
    "(PennyLane lightning.qubit / default.qubit, not real quantum hardware). "
    "SHAP explanations elsewhere in Paradox cover XGBoost log-odds (margin) only and are not proof of real-world causation."
)

try:
    from src.quantum.circuit import draw_circuit as _circuit_draw
    from src.quantum.circuit import get_circuit_summary as _circuit_summary

    _QUANTUM_CIRCUIT_BACKEND_AVAILABLE = True
except ImportError:
    _circuit_draw = None
    _circuit_summary = None
    _QUANTUM_CIRCUIT_BACKEND_AVAILABLE = False


def _load_json_if_exists(path_str: str) -> tuple[dict[str, Any] | None, str | None]:
    path = Path(path_str)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), path_str
    return None, None


def _pure_python_cnot_pairs(
    entanglement: str,
    correlation_pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None,
) -> list[tuple[int, int]]:
    if entanglement == "none":
        return []
    if entanglement == "all_to_all":
        return [
            (ctrl, tgt)
            for ctrl in range(NUM_QUBITS)
            for tgt in range(ctrl + 1, NUM_QUBITS)
        ]
    return [(int(c), int(t)) for c, t in (correlation_pairs or [])]


def _pure_python_circuit_summary(
    entanglement: str,
    correlation_pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
) -> dict[str, Any]:
    """Compute exact circuit summary metrics without requiring PennyLane/Torch."""
    cnot_pairs = _pure_python_cnot_pairs(entanglement, correlation_pairs)
    gates: list[dict[str, Any]] = []
    for layer_idx in range(NUM_LAYERS):
        for qubit in range(NUM_QUBITS):
            gates.append({"layer": layer_idx, "role": "encoding", "gate": "RY", "wires": [qubit]})
            gates.append({"layer": layer_idx, "role": "encoding", "gate": "RZ", "wires": [qubit]})
        for qubit in range(NUM_QUBITS):
            gates.append({"layer": layer_idx, "role": "trainable", "gate": "RY", "wires": [qubit]})
            gates.append({"layer": layer_idx, "role": "trainable", "gate": "RZ", "wires": [qubit]})
        for ctrl, tgt in cnot_pairs:
            gates.append({"layer": layer_idx, "role": "entanglement", "gate": "CNOT", "wires": [ctrl, tgt]})

    wire_depth = [0] * NUM_QUBITS
    for gate in gates:
        wires = gate["wires"]
        next_step = max(wire_depth[w] for w in wires) + 1
        for w in wires:
            wire_depth[w] = next_step

    return {
        "entanglement": entanglement,
        "num_qubits": NUM_QUBITS,
        "hilbert_space_dim": 2**NUM_QUBITS,
        "num_layers": NUM_LAYERS,
        "trainable_parameter_count": NUM_LAYERS * NUM_QUBITS * TRAINABLE_PARAMS_PER_QUBIT_PER_LAYER,
        "cnot_pairs_per_layer": cnot_pairs,
        "cnot_count_per_layer": len(cnot_pairs),
        "total_cnot_count": len(cnot_pairs) * NUM_LAYERS,
        "total_gate_count": len(gates),
        "estimated_depth": max(wire_depth, default=0),
        "simulation_backend": "structural-inspector (PennyLane/Torch unavailable locally)",
        "is_real_hardware": False,
    }


def _get_summary(
    entanglement: str,
    correlation_pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
) -> dict[str, Any]:
    if _QUANTUM_CIRCUIT_BACKEND_AVAILABLE and _circuit_summary is not None:
        return _circuit_summary(entanglement=entanglement, correlation_pairs=correlation_pairs)
    return _pure_python_circuit_summary(entanglement=entanglement, correlation_pairs=correlation_pairs)


def _render_ascii_fallback(entanglement: str, cnot_pairs: list[tuple[int, int]]) -> str:
    """Render a compact ASCII schematic when PennyLane qml.draw is unavailable."""
    lines = [
        f"6-Qubit, 2-Layer Data-Re-Uploading PQC (entanglement={entanglement}, classical simulation)",
        "Per-layer structure (repeated for Layer 0 and Layer 1):",
    ]
    for q in range(NUM_QUBITS):
        cnot_notes = []
        for ctrl, tgt in cnot_pairs:
            if q == ctrl:
                cnot_notes.append(f"CNOT(ctrl->q{tgt})")
            elif q == tgt:
                cnot_notes.append(f"CNOT(q{ctrl}->tgt)")
        tail = " — ".join(cnot_notes) if cnot_notes else "no CNOT"
        lines.append(
            f"  q{q}: ──RY(2*atan(x{q}))──RZ(2*atan(x{q}))──RY(theta)──RZ(phi)──[{tail}]──"
        )
    lines.append("Measurement: [ <PauliZ(q0)> ... <PauliZ(q5)> ] -> Linear(6, 1) logit")
    return "\n".join(lines)


st.markdown(
    """
    <div class="nb-hero">
        <div class="nb-hero-badges">
            <span class="nb-sticker nb-yellow nb-tilt-left">Classical Quantum Simulation</span>
            <span class="nb-sticker nb-teal nb-tilt-right">6 Qubits • 2 Re-Uploading Layers</span>
            <span class="nb-sticker nb-lime">Not Real Quantum Hardware</span>
        </div>
        <div class="nb-hero-title">⚛️ Quantum Diagnostics</div>
        <p class="nb-hero-sub">
            Inspect the 6-qubit, 2-layer data-re-uploading <b>HQNN circuit topology</b>, gate counts,
            ASAP circuit depth, and Stage-2 fraud-class <b>correlation CNOT pairs</b>—executed strictly
            on a classical quantum simulation (not real quantum hardware).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(QUANTUM_DIAGNOSTICS_DISCLAIMER)

dataset_stats, _ = _load_json_if_exists("artifacts/dataset_stats.json")
if dataset_stats is None:
    st.warning(
        "`artifacts/dataset_stats.json` is not present. Real full-dataset metrics are not shown or invented; "
        "interactive probe values below use clearly labeled STUB / SAMPLE DATA."
    )
    stub_banner()

cnot_artifact, cnot_path = _load_json_if_exists("artifacts/models/cnot_pairs.json")
hqnn_train_meta, hqnn_train_path = _load_json_if_exists("artifacts/models/hqnn_training_full.json")

if cnot_artifact is not None and isinstance(cnot_artifact.get("pairs"), list):
    correlation_pairs = [
        (int(pair["control"]), int(pair["target"])) for pair in cnot_artifact["pairs"]
    ]
    pair_source_label = f"Stage-2 Artifact ({cnot_path})"
    is_stub_pairs = False
else:
    correlation_pairs = list(SYNTHETIC_DEV_CORRELATION_PAIRS)
    pair_source_label = "STUB / SAMPLE DATA (Synthetic Dev Pairs)"
    is_stub_pairs = True

summaries = {
    cfg: _get_summary(
        cfg,
        correlation_pairs=correlation_pairs if cfg == "correlation" else None,
    )
    for cfg in VALID_ENTANGLEMENT_CONFIGS
}

with st.container(border=True):
    st.markdown('<div class="nb-card-title">Circuit Topology Controls</div>', unsafe_allow_html=True)
    ctrl_left, ctrl_right = st.columns([1.4, 2.0], gap="large")
    with ctrl_left:
        selected_entanglement = st.selectbox(
            "Select entanglement configuration to inspect",
            options=list(VALID_ENTANGLEMENT_CONFIGS),
            index=2,
            format_func=lambda cfg: {
                "none": "none (0 CNOTs/layer — Product-State Baseline)",
                "all_to_all": "all_to_all (15 CNOTs/layer — Dense Entanglement)",
                "correlation": f"correlation ({len(correlation_pairs)} CNOTs/layer — Stage-2 Sparse Graph)",
            }[cfg],
        )
    with ctrl_right:
        sample_x6_preset = st.selectbox(
            "STUB / SAMPLE DATA: 6-feature angle-encoding preview",
            options=[
                "STUB Sample A — Borderline Uncertainty [0.40, -1.20, 0.85, -0.30, 0.15, -0.60]",
                "STUB Sample B — High-Magnitude Input [-2.50, 1.90, -1.75, 0.90, -0.45, 1.10]",
            ],
        )

selected_summary = summaries[selected_entanglement]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Qubits / Hilbert Dim", f"{selected_summary['num_qubits']} / {selected_summary['hilbert_space_dim']}")
k2.metric("Layers / Trainable Params", f"{selected_summary['num_layers']} / {selected_summary['trainable_parameter_count']}")
k3.metric("Total CNOT Gates", f"{selected_summary['total_cnot_count']} ({selected_summary['cnot_count_per_layer']}/layer)")
k4.metric("ASAP Est. Circuit Depth", str(selected_summary["estimated_depth"]))

st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

col_left, col_right = st.columns([1.15, 1.35], gap="large")

with col_left:
    backend_badge = (
        f"Simulator: {selected_summary['simulation_backend']}"
        if _QUANTUM_CIRCUIT_BACKEND_AVAILABLE
        else "Structural Inspector (Simulator Standby)"
    )
    pair_badge_cls = "nb-orange" if is_stub_pairs else "nb-emerald"
    train_note = (
        f"Routed train/val rows in {hqnn_train_path}: {hqnn_train_meta.get('train_rows', 'N/A')} / "
        f"{hqnn_train_meta.get('validation_rows', 'N/A')} (final test untouched)"
        if hqnn_train_meta is not None
        else "Training metadata artifact not found (STUB / SAMPLE mode)"
    )

    st.markdown(
        f"""
        <div class="nb-card">
            <div class="nb-card-title">Circuit &amp; Simulator Telemetry</div>
            <div style="margin-bottom: 0.85rem; display: flex; gap: 0.55rem; flex-wrap: wrap;">
                <span class="nb-sticker nb-yellow nb-tilt-left">is_real_hardware: False</span>
                <span class="nb-sticker {pair_badge_cls}">{html.escape(pair_source_label)}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Quantum Execution Mode</span>
                <span class="nb-row-value">Classical {html.escape(QUANTUM_LABEL.title())}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Backend Device</span>
                <span class="nb-row-value">{html.escape(str(selected_summary['simulation_backend']))}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Angle Encoding</span>
                <span class="nb-row-value">2 * arctan(x) into (-pi, pi)</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Total Gate Count (2 Layers)</span>
                <span class="nb-row-value">{selected_summary['total_gate_count']}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">CNOT Pairs per Layer</span>
                <span class="nb-row-value">{html.escape(str(selected_summary['cnot_pairs_per_layer']))}</span>
            </div>
            <div class="nb-row">
                <span class="nb-row-label">Artifact Context</span>
                <span class="nb-row-value">{html.escape(train_note)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"{backend_badge}. Note: Quantum diagnostics reflect classical simulator circuit structure, "
        "not real quantum hardware execution."
    )

with col_right:
    comp_df = pd.DataFrame(
        [
            {
                "Entanglement": cfg,
                "Total CNOTs": summaries[cfg]["total_cnot_count"],
                "ASAP Depth": summaries[cfg]["estimated_depth"],
                "Total Gates": summaries[cfg]["total_gate_count"],
            }
            for cfg in VALID_ENTANGLEMENT_CONFIGS
        ]
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Total CNOTs",
            x=comp_df["Entanglement"],
            y=comp_df["Total CNOTs"],
            marker=dict(color="#F97316", line=dict(color="#161616", width=2)),
            text=comp_df["Total CNOTs"],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="ASAP Est. Depth",
            x=comp_df["Entanglement"],
            y=comp_df["ASAP Depth"],
            marker=dict(color="#A3E635", line=dict(color="#161616", width=2)),
            text=comp_df["ASAP Depth"],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Total Gates",
            x=comp_df["Entanglement"],
            y=comp_df["Total Gates"],
            marker=dict(color="#1E3A4C", line=dict(color="#161616", width=2)),
            text=comp_df["Total Gates"],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(
            text="CIRCUIT COMPLEXITY BY ENTANGLEMENT TOPOLOGY",
            font=dict(size=15, color="#161616", family="Inter, sans-serif"),
            x=0,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFDF9",
        font=dict(color="#161616", family="Inter, sans-serif"),
        height=340,
        margin=dict(l=16, r=24, t=58, b=28),
        yaxis=dict(
            title="Count / Depth Steps",
            range=[0, max(comp_df["Total Gates"]) * 1.18],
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

with st.container(border=True):
    st.markdown(
        '<div class="nb-card-title">Circuit Schematic &amp; STUB Sample Angle Preview</div>',
        unsafe_allow_html=True,
    )
    if _QUANTUM_CIRCUIT_BACKEND_AVAILABLE and _circuit_draw is not None:
        diagram_text = _circuit_draw(
            entanglement=selected_entanglement,
            correlation_pairs=correlation_pairs if selected_entanglement == "correlation" else None,
        )
    else:
        diagram_text = _render_ascii_fallback(
            selected_entanglement,
            selected_summary["cnot_pairs_per_layer"],
        )
    st.code(diagram_text, language="text")

    sample_vals = (
        [0.40, -1.20, 0.85, -0.30, 0.15, -0.60]
        if "Sample A" in sample_x6_preset
        else [-2.50, 1.90, -1.75, 0.90, -0.45, 1.10]
    )
    import math

    feature_names = (
        cnot_artifact.get("features", [f"Q{i}" for i in range(NUM_QUBITS)])
        if cnot_artifact is not None
        else [f"Q{i}" for i in range(NUM_QUBITS)]
    )
    angle_df = pd.DataFrame(
        [
            {
                "Qubit": idx,
                "Feature (V1-V28)": feature_names[idx] if idx < len(feature_names) else f"Q{idx}",
                "STUB Sample Input (x)": round(val, 3),
                "Encoded Angle 2*arctan(x) [rad]": round(2.0 * math.atan(val), 4),
            }
            for idx, val in enumerate(sample_vals)
        ]
    )
    st.caption("STUB / SAMPLE DATA: Illustrative 6-feature angle-encoding transform (not real ULB transactions).")
    st.dataframe(angle_df, width="stretch", hide_index=True)

if cnot_artifact is not None and isinstance(cnot_artifact.get("pairs"), list):
    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
    graph_col, img_col = st.columns([1.25, 1.0], gap="large")
    with graph_col:
        with st.container(border=True):
            st.markdown(
                '<div class="nb-card-title">Stage-2 Fraud-Class Correlation CNOT Pairs (Artifact)</div>',
                unsafe_allow_html=True,
            )
            pairs_df = pd.DataFrame(
                [
                    {
                        "Control Qubit": p["control"],
                        "Control Feature": p["control_feature"],
                        "Target Qubit": p["target"],
                        "Target Feature": p["target_feature"],
                        "Spearman Corr": round(float(p["correlation"]), 4),
                        "|Corr|": round(float(p["abs_correlation"]), 4),
                    }
                    for p in cnot_artifact["pairs"]
                ]
            )
            st.dataframe(pairs_df, width="stretch", hide_index=True)
            st.caption(
                f"Method: {cnot_artifact.get('method', 'spearman')} | "
                f"Fraud training rows used: {cnot_artifact.get('num_fraud_rows_used', 'N/A')} | "
                "Feature names remain anonymized V1–V28; correlation does not prove real-world causation."
            )
    with img_col:
        plot_path = next(
            (
                Path(p)
                for p in ("artifacts/plots/correlation_graph.png", "artifacts/plots/fraud_correlation_graph.png")
                if Path(p).is_file()
            ),
            None,
        )
        with st.container(border=True):
            st.markdown(
                '<div class="nb-card-title">Stage-2 Correlation Graph Plot</div>',
                unsafe_allow_html=True,
            )
            if plot_path is not None:
                st.image(str(plot_path), caption=f"Loaded from {plot_path.as_posix()}")
            else:
                st.info("Correlation graph plot image not generated yet.")

st.caption(
    "Disclaimers: Quantum diagnostics represent a classical quantum simulation (not real quantum hardware). "
    "SHAP explanations elsewhere in Paradox cover XGBoost log-odds (margin) only and do not prove real-world causation."
)
