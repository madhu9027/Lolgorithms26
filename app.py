<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> f82a5ee2b39636102ffdd9e6837d886e29d09f41
import json
from pathlib import Path
import streamlit as st
from src.ui_helpers import stub_banner

st.set_page_config(
    page_title="Paradox | Editorial Fraud Triage",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Bebas+Neue&family=Inter:wght@400;500;600;700;800&display=swap');

/* Graph-paper cream canvas */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #F5EFE6;
    background-image:
        linear-gradient(to right, rgba(22, 22, 22, 0.06) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(22, 22, 22, 0.06) 1px, transparent 1px);
    background-size: 28px 28px;
    color: #161616;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Editorial typography */
h1, h2, .nb-display {
    font-family: 'Anton', 'Bebas Neue', Impact, sans-serif !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #161616 !important;
    line-height: 1.05;
}
h3 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #161616 !important;
}
p, li, label, span {
    color: #161616;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EDE4D5;
    border-right: 3px solid #161616;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
    border: 2px solid transparent;
    border-radius: 4px;
    margin-bottom: 0.2rem;
    font-weight: 600;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: #A3E635;
    border: 2px solid #161616;
    box-shadow: 3px 3px 0px #161616;
    font-weight: 800;
}
.nb-sidebar-brand {
    background-color: #161616;
    color: #F5EFE6 !important;
    border: 2px solid #161616;
    box-shadow: 4px 4px 0px #F97316;
    border-radius: 4px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.85rem;
}
.nb-sidebar-title {
    font-family: 'Anton', 'Bebas Neue', sans-serif;
    font-size: 1.45rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #F5EFE6 !important;
    margin: 0;
    line-height: 1.05;
}
.nb-sidebar-sub {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #FACC15 !important;
    margin: 0.25rem 0 0 0;
}
.nb-sidebar-status {
    background-color: #FFFDF9;
    border: 2px solid #161616;
    box-shadow: 3px 3px 0px #161616;
    border-radius: 4px;
    padding: 0.7rem 0.85rem;
    margin-top: 0.75rem;
    font-size: 0.8rem;
    line-height: 1.45;
    color: #161616;
}

/* Sticker-pill badges */
.nb-sticker {
    display: inline-block;
    padding: 0.25rem 0.85rem;
    border: 2px solid #161616;
    box-shadow: 3px 3px 0px #161616;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    line-height: 1.25;
}
.nb-tilt-left { transform: rotate(-2deg); }
.nb-tilt-right { transform: rotate(2deg); }
.nb-lime { background-color: #A3E635; color: #161616 !important; }
.nb-orange { background-color: #F97316; color: #161616 !important; }
.nb-teal { background-color: #1E3A4C; color: #F5EFE6 !important; }
.nb-emerald { background-color: #10B981; color: #161616 !important; }
.nb-yellow { background-color: #FACC15; color: #161616 !important; }
.nb-charcoal { background-color: #161616; color: #F5EFE6 !important; }

/* Cream Hero & Editorial Cards */
.nb-hero {
    background-color: #FFFDF9;
    border: 2px solid #161616;
    box-shadow: 7px 7px 0px #161616;
    border-radius: 4px;
    padding: 1.45rem 1.7rem;
    margin-bottom: 1.25rem;
}
.nb-hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
    margin-bottom: 0.85rem;
    align-items: center;
}
.nb-hero-title {
    font-family: 'Anton', 'Bebas Neue', Impact, sans-serif;
    font-size: 2.55rem;
    text-transform: uppercase;
    letter-spacing: 0.025em;
    color: #161616 !important;
    margin: 0 0 0.45rem 0;
    line-height: 1.02;
}
.nb-hero-sub {
    font-size: 1rem;
    font-weight: 500;
    color: #161616 !important;
    margin: 0;
    line-height: 1.5;
    max-width: 920px;
}

/* High-contrast charcoal band */
.nb-dark-band {
    background-color: #161616;
    color: #F5EFE6 !important;
    border: 2px solid #161616;
    box-shadow: 7px 7px 0px #F97316;
    border-radius: 4px;
    padding: 1.25rem 1.4rem;
    margin: 1rem 0 1.4rem 0;
}
.nb-dark-band-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    border-bottom: 1px solid rgba(245, 239, 230, 0.22);
    padding-bottom: 0.65rem;
    margin-bottom: 1rem;
}
.nb-dark-band-title {
    font-family: 'Anton', 'Bebas Neue', sans-serif;
    font-size: 1.35rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #F5EFE6 !important;
}
.nb-dark-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
}
@media (max-width: 900px) {
    .nb-dark-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.nb-dark-stat {
    background-color: #222222;
    border: 2px solid #F5EFE6;
    border-radius: 4px;
    padding: 0.85rem 1rem;
}
.nb-dark-stat-label {
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #FACC15 !important;
    margin-bottom: 0.3rem;
}
.nb-dark-stat-value {
    font-family: 'Anton', 'Bebas Neue', sans-serif;
    font-size: 1.85rem;
    letter-spacing: 0.03em;
    color: #F5EFE6 !important;
    line-height: 1.05;
}
.nb-dark-stat-note {
    font-size: 0.76rem;
    color: #D6CFC2 !important;
    margin-top: 0.25rem;
}

/* Tilted Architecture Stage Cards */
.nb-arch-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.95rem;
    margin: 0.75rem 0 1.25rem 0;
}
@media (max-width: 1050px) {
    .nb-arch-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.nb-stage-card {
    border: 2px solid #161616;
    box-shadow: 5px 5px 0px #161616;
    border-radius: 4px;
    padding: 1rem 0.95rem;
    min-height: 156px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.nb-stage-num {
    font-family: 'Anton', 'Bebas Neue', sans-serif;
    font-size: 1.55rem;
    line-height: 1;
    letter-spacing: 0.03em;
    margin-bottom: 0.35rem;
}
.nb-stage-title {
    font-family: 'Anton', 'Bebas Neue', sans-serif;
    font-size: 1.22rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    line-height: 1.08;
    margin-bottom: 0.45rem;
}
.nb-stage-desc {
    font-size: 0.82rem;
    font-weight: 600;
    line-height: 1.38;
}
.nb-stage-1 { background-color: #FACC15; color: #161616 !important; transform: rotate(-1.2deg); }
.nb-stage-2 { background-color: #A3E635; color: #161616 !important; transform: rotate(1deg); }
.nb-stage-3 { background-color: #F97316; color: #161616 !important; transform: rotate(-0.9deg); }
.nb-stage-4 { background-color: #1E3A4C; color: #F5EFE6 !important; transform: rotate(1.2deg); }
.nb-stage-4 * { color: #F5EFE6 !important; }
.nb-stage-5 { background-color: #10B981; color: #161616 !important; transform: rotate(-1deg); }

/* Reusable detail card */
.nb-card {
    background-color: #FFFDF9;
    border: 2px solid #161616;
    box-shadow: 5px 5px 0px #161616;
    border-radius: 4px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.95rem;
}
.nb-card-title {
    font-family: 'Inter', sans-serif;
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #161616 !important;
    border-bottom: 2px solid #161616;
    padding-bottom: 0.4rem;
    margin-bottom: 0.7rem;
}
.nb-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.44rem 0;
    border-bottom: 1px dashed rgba(22, 22, 22, 0.25);
    font-size: 0.92rem;
}
.nb-row:last-child { border-bottom: none; }
.nb-row-label { font-weight: 600; color: #161616; }
.nb-row-value { font-weight: 800; color: #161616; font-variant-numeric: tabular-nums; }

/* Native Streamlit metrics, containers, buttons, tables & alerts */
div[data-testid="stMetric"] {
    background-color: #FFFDF9;
    border: 2px solid #161616;
    box-shadow: 4px 4px 0px #161616;
    border-radius: 4px;
    padding: 0.85rem 1rem;
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.76rem !important;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #161616 !important;
}
div[data-testid="stMetricValue"] {
    font-family: 'Anton', 'Bebas Neue', sans-serif !important;
    font-size: 1.9rem !important;
    letter-spacing: 0.02em;
    color: #161616 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > .nb-card-title),
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFDF9;
    border: 2px solid #161616 !important;
    box-shadow: 5px 5px 0px #161616;
    border-radius: 4px !important;
}
div.stButton > button {
    background-color: #FACC15;
    color: #161616 !important;
    border: 2px solid #161616 !important;
    box-shadow: 3px 3px 0px #161616;
    border-radius: 4px !important;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
div.stButton > button:hover {
    background-color: #A3E635;
    transform: translate(-1px, -1px);
    box-shadow: 4px 4px 0px #161616;
}
div[data-testid="stAlert"] {
    border: 2px solid #161616 !important;
    box-shadow: 4px 4px 0px #161616;
    border-radius: 4px !important;
}
div[data-testid="stDataFrame"] {
    border: 2px solid #161616;
    border-radius: 4px;
}
</style>
"""

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def _find_dataset_stats() -> tuple[dict | None, str | None]:
    for candidate in ("artifacts/dataset_stats.json", "artifacts/reports/dataset_stats.json"):
        path = Path(candidate)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8")), candidate
    return None, None


def overview_page():
    st.markdown(
        """
        <div class="nb-hero">
            <div class="nb-hero-badges">
                <span class="nb-sticker nb-lime nb-tilt-left">Hybrid Fraud Triage</span>
                <span class="nb-sticker nb-yellow nb-tilt-right">Classical Quantum Simulation</span>
                <span class="nb-sticker nb-teal">XGBoost Gate</span>
            </div>
            <div class="nb-hero-title">🛡️ PARADOX: Credit Card Fraud Detection</div>
            <p class="nb-hero-sub">
                Editorial pipeline overview: <b>XGBoost</b> scores every transaction first and routes only
                the most uncertain borderline cases to a <b>quantum simulation</b>
                (classical simulator, not real quantum hardware).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats, stats_source = _find_dataset_stats()
    if stats is not None:
        total_rows = stats.get("total_rows", stats.get("total"))
        fraud_rows = stats.get("fraud_rows", stats.get("fraud"))
        fraud_rate = stats.get("fraud_rate_pct")
        if fraud_rate is None and isinstance(total_rows, (int, float)) and total_rows:
            fraud_rate = (float(fraud_rows or 0) / float(total_rows)) * 100.0

        total_display = f"{int(total_rows):,}" if isinstance(total_rows, (int, float)) else "N/A"
        fraud_display = f"{int(fraud_rows):,}" if isinstance(fraud_rows, (int, float)) else "N/A"
        rate_display = f"{float(fraud_rate):.3f}%" if isinstance(fraud_rate, (int, float)) else "N/A"
        band_badge = '<span class="nb-sticker nb-emerald">Artifacts Loaded</span>'
        source_note = f"Loaded from {stats_source}"
    else:
        st.warning(
            "`artifacts/dataset_stats.json` not found yet. Run the training/evaluation scripts to generate it. "
            "No real dataset metrics are shown or invented."
        )
        stub_banner()
        total_display = "NOT GENERATED"
        fraud_display = "NOT GENERATED"
        rate_display = "NOT GENERATED"
        band_badge = '<span class="nb-sticker nb-orange">Stub / Sample Mode</span>'
        source_note = "Awaiting artifacts/dataset_stats.json"

    st.markdown(
        f"""
        <div class="nb-dark-band">
            <div class="nb-dark-band-header">
                <span class="nb-dark-band-title">Dataset &amp; Triage Telemetry Band</span>
                {band_badge}
            </div>
            <div class="nb-dark-grid">
                <div class="nb-dark-stat">
                    <div class="nb-dark-stat-label">Transactions</div>
                    <div class="nb-dark-stat-value">{total_display}</div>
                    <div class="nb-dark-stat-note">{source_note}</div>
                </div>
                <div class="nb-dark-stat">
                    <div class="nb-dark-stat-label">Fraud Cases</div>
                    <div class="nb-dark-stat-value">{fraud_display}</div>
                    <div class="nb-dark-stat-note">Verified positive class count</div>
                </div>
                <div class="nb-dark-stat">
                    <div class="nb-dark-stat-label">Fraud Rate</div>
                    <div class="nb-dark-stat-value">{rate_display}</div>
                    <div class="nb-dark-stat-note">Class imbalance baseline</div>
                </div>
                <div class="nb-dark-stat">
                    <div class="nb-dark-stat-label">Quantum Stage</div>
                    <div class="nb-dark-stat-value">SIMULATION</div>
                    <div class="nb-dark-stat-note">Classical simulator, not hardware</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Disclaimers: Quantum outputs come from a classical quantum simulation (not real quantum hardware). "
        "SHAP explanations cover XGBoost log-odds (margin) only and are not proof of real-world causation."
    )


ORDERED_SUBPAGES = [
    ("transaction_detection.py", "Transaction Detection", "🔍"),
    ("adaptive_routing.py", "Adaptive Routing", "🔀"),
    ("explainability.py", "Explainability", "🧠"),
    ("what_if_lab.py", "What-If Lab", "🧪"),
    ("quantum_diagnostics.py", "Quantum Diagnostics", "⚛️"),
    ("model_comparison.py", "Model Comparison", "⚖️"),
    ("evaluation.py", "Evaluation & Financials", "📈"),
]


def _pretty_title(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").title()


def _build_navigation_pages() -> list:
    nav_pages = [st.Page(overview_page, title="Overview", icon="📊", default=True)]
    pages_dir = Path("pages")
    if not pages_dir.is_dir():
        return nav_pages

    registered = {"overview.py"}
    for filename, title, icon in ORDERED_SUBPAGES:
        page_path = pages_dir / filename
        if page_path.is_file():
            nav_pages.append(
                st.Page(str(page_path).replace("\\", "/"), title=title, icon=icon)
            )
            registered.add(filename)

    for page_path in sorted(pages_dir.glob("*.py")):
        if page_path.name.startswith("_") or page_path.name in registered:
            continue
        nav_pages.append(
            st.Page(
                str(page_path).replace("\\", "/"),
                title=_pretty_title(page_path.name),
            )
        )

    return nav_pages


with st.sidebar:
    st.markdown(
        """
        <div class="nb-sidebar-brand">
            <div class="nb-sidebar-title">🛡️ Paradox</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Neo-Brutalist Editorial Dashboard • Quantum Simulation Pipeline")

    _, found_path = _find_dataset_stats()
    if found_path:
        st.markdown(
            f"""
            <div class="nb-sidebar-status">
                <span class="nb-sticker nb-emerald" style="margin-bottom:0.4rem;">Artifacts Ready</span><br/>
                Found <code>{found_path}</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="nb-sidebar-status">
                <span class="nb-sticker nb-orange" style="margin-bottom:0.4rem;">Stub / Sample Mode</span><br/>
                <code>artifacts/dataset_stats.json</code> missing. Real dataset metrics are not invented.
            </div>
            """,
            unsafe_allow_html=True,
        )

pg = st.navigation(_build_navigation_pages())
pg.run()
<<<<<<< HEAD
=======
﻿import numpy as np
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
>>>>>>> origin/main
=======
>>>>>>> f82a5ee2b39636102ffdd9e6837d886e29d09f41
