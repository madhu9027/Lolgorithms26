"""Fraud-class correlation graph and sparse CNOT pair selection for Q-Triage (Stage 2).

Computes pairwise feature correlations strictly on fraud-labelled training rows
for the 6 selected ``V1``–``V28`` features, selects the strongest sparse CNOT
pairs by absolute correlation, handles small/unstable fraud samples safely,
and visualizes the correlation graph.

Correlation method choice:
    Uses **Spearman rank correlation** by default (``method="spearman"``).
    In the ULB credit-card fraud dataset, fraud examples inside a training fold
    or routed subset can be few and contain heavy-tailed PCA outliers. Spearman
    rank correlation is robust to outliers and non-Gaussian skew while capturing
    monotonic relationships aligned with our ``2 * arctan(x)`` angle encoding.

Sparse CNOT count choice:
    Picks ``k = 5`` CNOT pairs per layer by default (out of 15 possible pairs in
    ``all_to_all``). Five edges is the minimum needed to span all 6 qubits in a
    connected graph while cutting CNOT gates by 67% (10 total vs 30 across 2
    layers), lowering circuit depth, simulator runtime, and noise exposure.

Important safeguards:
- Never use test rows or ``Class`` as an input feature.
- Only ``V1``–``V28`` feature names are permitted; never invent real-world
  meanings for these anonymized PCA components.
- Correlation between features NEVER implies causation.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from src.quantum.circuit import NUM_QUBITS, build_quantum_circuit, get_circuit_summary
from src.quantum.feature_selection import (
    TARGET_COLUMN_NAME,
    extract_selected_features,
    is_eligible_v_feature,
    select_top_features,
    select_top_features_with_scores,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TEMPORARY CONSTANTS — will later come from src/config.py
# ---------------------------------------------------------------------------
DEFAULT_CORR_METHOD: str = "spearman"
DEFAULT_NUM_CORRELATION_CNOTS: int = 5  # Fewer than all-to-all's 15; spans 6 qubits
MIN_FRAUD_ROWS_FOR_CORR: int = 5
DEFAULT_MIN_ABS_CORR: float = 0.05
DEFAULT_GRAPH_OUTPUT_PATH: Path = Path("artifacts/plots/fraud_correlation_graph.png")


def filter_fraud_training_rows(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray | Sequence[int],
    selected_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return fraud-labelled training rows only (``y_train == 1``), excluding ``Class``.

    Safe to call inside each cross-validation training fold without touching
    validation or test partitions.
    """
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(f"Expected X_train to be a pandas DataFrame, got {type(X_train).__name__}.")

    y_arr = np.asarray(y_train).reshape(-1)
    if len(y_arr) != len(X_train):
        raise ValueError(
            f"Length mismatch between X_train ({len(X_train)}) and y_train ({len(y_arr)})."
        )

    fraud_mask = y_arr == 1
    fraud_df = X_train.loc[fraud_mask].copy()
    if TARGET_COLUMN_NAME in fraud_df.columns:
        fraud_df = fraud_df.drop(columns=[TARGET_COLUMN_NAME])

    if selected_features is not None:
        fraud_df = extract_selected_features(fraud_df, selected_features)

    return fraud_df


def _coerce_fraud_dataframe(
    X_fraud: pd.DataFrame | np.ndarray,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Validate and convert ``X_fraud`` into a clean DataFrame of ``V1``–``V28`` columns."""
    if isinstance(X_fraud, pd.DataFrame):
        df = X_fraud.copy()
        if feature_names is not None:
            df = df.loc[:, list(feature_names)].copy()
    else:
        arr = np.asarray(X_fraud, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X_fraud, got shape {arr.shape}.")
        if feature_names is None:
            raise ValueError(
                "feature_names (from V1–V28) must be provided when X_fraud is a NumPy array."
            )
        if len(feature_names) != arr.shape[1]:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) does not match "
                f"X_fraud columns ({arr.shape[1]})."
            )
        df = pd.DataFrame(arr, columns=list(feature_names))

    if TARGET_COLUMN_NAME in df.columns:
        raise ValueError(
            f"Data leakage safeguard: '{TARGET_COLUMN_NAME}' must not be present in X_fraud."
        )

    invalid_cols = [col for col in df.columns if not is_eligible_v_feature(str(col))]
    if invalid_cols:
        raise ValueError(
            f"Only anonymized features V1–V28 are permitted, got {invalid_cols}."
        )

    if df.shape[1] < 2:
        raise ValueError(f"At least 2 features are required for correlations, got {df.shape[1]}.")

    # Replace +/-inf with NaN and drop rows where all selected features are missing.
    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    return df.astype(float)


def _identity_corr_matrix(columns: Sequence[str]) -> pd.DataFrame:
    """Return a safe fallback correlation matrix (1.0 on diagonal, 0.0 off-diagonal)."""
    n = len(columns)
    return pd.DataFrame(np.eye(n, dtype=float), index=list(columns), columns=list(columns))


def fraud_correlation_matrix(
    X_fraud: pd.DataFrame | np.ndarray,
    feature_names: Sequence[str] | None = None,
    method: str = DEFAULT_CORR_METHOD,
    min_samples: int = MIN_FRAUD_ROWS_FOR_CORR,
) -> pd.DataFrame:
    """Compute pairwise feature correlations using fraud-labelled training rows only.

    Uses Spearman rank correlation by default for robustness against extreme
    PCA outliers and small fraud-sample counts inside CV folds.

    Safety handling for small or unstable samples:
    - If fewer than ``min_samples`` (default 5) valid fraud rows are available,
      sample correlations are statistically unreliable and can jump to +/-1.0 by
      chance. Logs a warning and returns a safe zero-off-diagonal fallback
      matrix so spurious CNOT gates are not wired.
    - If any feature has zero variance (constant across fraud rows), its
      undefined ``NaN`` off-diagonal entries are replaced with ``0.0`` and
      flagged in ``corr.attrs["stability"]``.

    Note: Feature correlation does not imply causation.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"Unsupported correlation method '{method}'. Use 'spearman' or 'pearson'.")
    if min_samples < 2:
        raise ValueError(f"min_samples must be at least 2, got {min_samples}.")

    df = _coerce_fraud_dataframe(X_fraud, feature_names=feature_names)
    cols = list(df.columns)
    n_rows = len(df)

    if n_rows < min_samples:
        reason = (
            f"Only {n_rows} fraud training row(s) available (minimum required for "
            f"stable correlation: {min_samples}). Returning 0.0 off-diagonal fallback "
            "to avoid wiring spurious CNOT pairs."
        )
        logger.warning(reason)
        corr_df = _identity_corr_matrix(cols)
        corr_df.attrs["stability"] = {
            "method": method,
            "n_fraud_rows": n_rows,
            "min_samples": min_samples,
            "is_stable": False,
            "fallback_applied": True,
            "zero_variance_features": [],
            "nan_pairs_replaced": 0,
            "reason": reason,
        }
        return corr_df

    zero_var_cols = [col for col in cols if df[col].nunique(dropna=True) <= 1]
    corr_df = df.corr(method=method)

    # Count off-diagonal NaNs before replacing them with 0.0.
    nan_mask = corr_df.isna().to_numpy().copy()
    np.fill_diagonal(nan_mask, False)
    nan_pairs_replaced = int(nan_mask.sum() // 2)

    corr_values = corr_df.to_numpy(dtype=float).copy()
    corr_values = np.nan_to_num(corr_values, nan=0.0, posinf=0.0, neginf=0.0)
    corr_values = np.clip(corr_values, -1.0, 1.0)
    np.fill_diagonal(corr_values, 1.0)
    corr_df = pd.DataFrame(corr_values, index=cols, columns=cols)

    is_stable = len(zero_var_cols) == 0 and nan_pairs_replaced == 0
    reason = None
    if not is_stable:
        reason = (
            f"Constant/zero-variance feature(s) in fraud rows: {zero_var_cols}; "
            f"replaced {nan_pairs_replaced} undefined pair(s) with 0.0."
        )
        logger.warning(reason)

    corr_df.attrs["stability"] = {
        "method": method,
        "n_fraud_rows": n_rows,
        "min_samples": min_samples,
        "is_stable": is_stable,
        "fallback_applied": False,
        "zero_variance_features": zero_var_cols,
        "nan_pairs_replaced": nan_pairs_replaced,
        "reason": reason,
    }
    return corr_df


def select_cnot_pairs(
    corr: pd.DataFrame | np.ndarray,
    k: int = DEFAULT_NUM_CORRELATION_CNOTS,
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
) -> list[tuple[int, int]]:
    """Select the top ``k`` qubit pairs ``(i, j)`` ranked by ``abs(corr[i, j])``.

    Convention:
    - Considers each unordered pair ``(i, j)`` with ``0 <= i < j < n_features``.
    - Picks at most ``k`` (default 5, fewer than ``all_to_all``'s 15) pairs whose
      absolute correlation is at least ``min_abs_corr`` (default 0.05).
    - Ties break deterministically by ``(i, j)``.
    - If ``corr`` is a zero-off-diagonal fallback matrix (e.g., from too few
      fraud rows), returns ``[]`` safely rather than adding arbitrary CNOTs.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}.")

    mat = corr.to_numpy(dtype=float) if isinstance(corr, pd.DataFrame) else np.asarray(corr, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square correlation matrix, got shape {mat.shape}.")

    n_features = mat.shape[0]
    max_pairs = n_features * (n_features - 1) // 2
    if k > max_pairs:
        raise ValueError(f"Requested k={k} pairs, but only {max_pairs} unique pairs exist.")
    if k == 0:
        return []

    candidates: list[tuple[float, int, int]] = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            val = float(mat[i, j])
            if np.isfinite(val) and abs(val) >= min_abs_corr:
                candidates.append((abs(val), i, j))

    # Sort descending by |correlation|, then ascending by (i, j) for determinism.
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [(i, j) for _, i, j in candidates[:k]]


def describe_cnot_pairs(
    cnot_pairs: Sequence[tuple[int, int]],
    corr: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Return readable metadata for each selected CNOT pair (never claiming causation)."""
    feature_names = list(corr.columns)
    details: list[dict[str, Any]] = []
    for ctrl, tgt in cnot_pairs:
        r_val = float(corr.iloc[ctrl, tgt])
        details.append(
            {
                "control_qubit": int(ctrl),
                "target_qubit": int(tgt),
                "feature_a": str(feature_names[ctrl]),
                "feature_b": str(feature_names[tgt]),
                "correlation": r_val,
                "abs_correlation": abs(r_val),
            }
        )
    return details


def plot_correlation_graph(
    corr: pd.DataFrame,
    cnot_pairs: Sequence[tuple[int, int]],
    output_path: str | Path = DEFAULT_GRAPH_OUTPUT_PATH,
    is_synthetic: bool = False,
) -> Path:
    """Draw the 6-feature fraud-class correlation heatmap + CNOT graph and save as PNG.

    Explicitly notes that correlation is computed on fraud-labelled training rows
    only and does not imply causation.
    """
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    feature_names = [str(col) for col in corr.columns]
    n_features = len(feature_names)
    mat = corr.to_numpy(dtype=float)

    fig, (ax_heat, ax_graph) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left panel: correlation matrix heatmap
    im = ax_heat.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax_heat.set_xticks(range(n_features))
    ax_heat.set_yticks(range(n_features))
    ax_heat.set_xticklabels(feature_names, rotation=30, ha="right")
    ax_heat.set_yticklabels(feature_names)
    ax_heat.set_title("Fraud-Class Correlation Matrix")
    for row_idx in range(n_features):
        for col_idx in range(n_features):
            val = mat[row_idx, col_idx]
            text_color = "white" if abs(val) > 0.6 else "black"
            ax_heat.text(
                col_idx,
                row_idx,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

    # Right panel: 6-qubit CNOT entanglement graph
    graph = nx.Graph()
    for idx, feat in enumerate(feature_names):
        graph.add_node(idx, label=f"q{idx}: {feat}")

    for ctrl, tgt in cnot_pairs:
        r_val = float(mat[ctrl, tgt])
        graph.add_edge(ctrl, tgt, weight=abs(r_val), corr=r_val)

    pos = nx.circular_layout(graph)
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax_graph,
        node_size=1350,
        node_color="#e8f1fa",
        edgecolors="#1f4e79",
        linewidths=2.0,
    )
    labels = nx.get_node_attributes(graph, "label")
    nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax_graph, font_size=9, font_weight="bold")

    if cnot_pairs:
        edge_colors = [
            "#c0392b" if graph[u][v]["corr"] < 0 else "#1f77b4"
            for u, v in graph.edges()
        ]
        edge_widths = [1.5 + 3.5 * graph[u][v]["weight"] for u, v in graph.edges()]
        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax_graph,
            edge_color=edge_colors,
            width=edge_widths,
        )
        edge_labels = {
            (u, v): f"r={graph[u][v]['corr']:+.2f}"
            for u, v in graph.edges()
        }
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, ax=ax_graph, font_size=8)
    else:
        ax_graph.text(
            0.0,
            0.0,
            "No CNOT edges selected\n(0-CNOT safe fallback)",
            ha="center",
            va="center",
            fontsize=10,
            color="#7f8c8d",
        )

    ax_graph.set_title(f"Selected CNOT Entanglement Graph ({len(cnot_pairs)} pairs)")
    ax_graph.axis("off")

    prefix = "[SYNTHETIC, DEVELOPMENT ONLY] " if is_synthetic else ""
    stability_info = corr.attrs.get("stability", {})
    method_used = stability_info.get("method", DEFAULT_CORR_METHOD)
    n_fraud = stability_info.get("n_fraud_rows", "?")
    fig.suptitle(
        f"{prefix}Q-Triage Stage 2 ({method_used.title()}, n_fraud={n_fraud}) — "
        "Correlation Does Not Imply Causation",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(target_path, dpi=150)
    plt.close(fig)
    return target_path


def build_correlation_graph(
    train_df: pd.DataFrame,
    booster: Any,
    k: int = DEFAULT_NUM_CORRELATION_CNOTS,
    json_path: str | Path = Path("artifacts/models/cnot_pairs.json"),
    graph_path: str | Path = DEFAULT_GRAPH_OUTPUT_PATH,
) -> dict[str, Any]:
    """Build Stage-2 features, fraud-only correlations, and sparse CNOT output.

    ``train_df`` must be the caller's development training partition (or one
    cross-validation training fold). Only its fraud-labelled rows are used for
    correlations; test rows are never accessed by this function. The Booster
    must therefore be fitted on the corresponding training partition.

    k=5 is used because it is sparse (five of 15 possible pairs), keeps all six
    qubits addressable in this small graph, and reduces CNOT count/depth relative
    to all-to-all entanglement while retaining the strongest fraud correlations.
    """
    if not isinstance(train_df, pd.DataFrame):
        raise TypeError(
            f"Expected train_df to be a pandas DataFrame, got {type(train_df).__name__}."
        )
    if TARGET_COLUMN_NAME not in train_df.columns:
        raise ValueError(
            f"train_df must contain the '{TARGET_COLUMN_NAME}' label column."
        )
    if k != DEFAULT_NUM_CORRELATION_CNOTS:
        raise ValueError(
            f"Only k={DEFAULT_NUM_CORRELATION_CNOTS} is supported by the quantum bottleneck."
        )

    feature_names = [str(col) for col in train_df.columns if str(col) != TARGET_COLUMN_NAME]
    selected_features, feature_scores = select_top_features_with_scores(
        booster,
        k=NUM_QUBITS,
        feature_names=feature_names,
        importance_type="gain",
    )

    X_fraud = filter_fraud_training_rows(
        train_df,
        train_df[TARGET_COLUMN_NAME].to_numpy(),
        selected_features=selected_features,
    )
    correlation_matrix = fraud_correlation_matrix(X_fraud)
    cnot_pairs = select_cnot_pairs(
        correlation_matrix,
        k=k,
        min_abs_corr=DEFAULT_MIN_ABS_CORR,
    )

    qubit_mapping = {
        str(feature): {"qubit": qubit, "feature": str(feature)}
        for qubit, feature in enumerate(selected_features)
    }
    pair_details = describe_cnot_pairs(cnot_pairs, correlation_matrix)
    stability = dict(correlation_matrix.attrs.get("stability", {}))
    num_fraud_rows = len(X_fraud)

    json_payload = {
        "features": selected_features,
        "qubit_mapping": qubit_mapping,
        "pairs": [
            {
                "control": detail["control_qubit"],
                "target": detail["target_qubit"],
                "control_feature": detail["feature_a"],
                "target_feature": detail["feature_b"],
                "correlation": detail["correlation"],
                "abs_correlation": detail["abs_correlation"],
            }
            for detail in pair_details
        ],
        "method": DEFAULT_CORR_METHOD,
        "num_fraud_rows_used": num_fraud_rows,
        "stability": stability,
    }
    json_target = Path(json_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    plot_target = plot_correlation_graph(
        correlation_matrix,
        cnot_pairs,
        output_path=graph_path,
        is_synthetic=False,
    )

    return {
        "features": selected_features,
        "correlation_matrix": correlation_matrix,
        "stability": stability,
        "cnot_pairs": cnot_pairs,
        "feature_scores": feature_scores,
        "num_fraud_rows_used": num_fraud_rows,
        "qubit_mapping": qubit_mapping,
        "json_path": json_target,
        "graph_path": plot_target,
    }


def _generate_synthetic_v_dataset(
    n_samples: int = 120,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a small fake V1–V28 dataset (SYNTHETIC, DEVELOPMENT ONLY)."""
    rng = np.random.default_rng(seed)
    v_cols = [f"V{i}" for i in range(1, 29)]
    data = rng.normal(0.0, 1.0, size=(n_samples, len(v_cols)))
    df = pd.DataFrame(data, columns=v_cols)

    # Inject synthetic correlations among fraud rows so the graph has clear signal.
    y = np.zeros(n_samples, dtype=int)
    fraud_indices = np.arange(0, n_samples, 6)  # 20 synthetic fraud rows
    y[fraud_indices] = 1
    df.loc[fraud_indices, "V14"] -= 2.2
    df.loc[fraud_indices, "V17"] = 0.85 * df.loc[fraud_indices, "V14"] + rng.normal(0, 0.25, len(fraud_indices))
    df.loc[fraud_indices, "V12"] = -0.78 * df.loc[fraud_indices, "V14"] + rng.normal(0, 0.3, len(fraud_indices))
    df.loc[fraud_indices, "V10"] += 1.6
    df.loc[fraud_indices, "V4"] = 0.72 * df.loc[fraud_indices, "V10"] + rng.normal(0, 0.3, len(fraud_indices))
    df.loc[fraud_indices, "V11"] += 1.4

    # Add non-V columns (Time, Amount) to verify select_top_features excludes them.
    df["Time"] = rng.uniform(0, 1000, size=n_samples)
    df["Amount"] = rng.exponential(50.0, size=n_samples)
    return df, pd.Series(y, name=TARGET_COLUMN_NAME)


def _run_synthetic_dev_demo() -> None:
    """Test Stage 2 (feature selection + correlation graph) on fake data."""
    import tempfile
    import xgboost as xgb

    X_syn, y_syn = _generate_synthetic_v_dataset(n_samples=120, seed=42)
    print("=== Q-Triage Stage 2 Demo (SYNTHETIC, DEVELOPMENT ONLY) ===")
    print(f"Synthetic training DataFrame shape: {X_syn.shape}, fraud rows: {int((y_syn == 1).sum())}")

    # Fit a small synthetic XGBoost classifier strictly on the synthetic training fold.
    xgb_model = xgb.XGBClassifier(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.2,
        random_state=42,
        eval_metric="logloss",
    )
    xgb_model.fit(X_syn, y_syn)

    top6 = select_top_features(xgb_model, k=NUM_QUBITS)
    print(f"Selected top 6 V-features: {top6}")

    X_fraud = filter_fraud_training_rows(X_syn, y_syn, selected_features=top6)
    corr_df = fraud_correlation_matrix(X_fraud)
    cnot_pairs = select_cnot_pairs(corr_df, k=DEFAULT_NUM_CORRELATION_CNOTS)
    print(f"Correlation stability metadata: {corr_df.attrs['stability']}")
    print(f"Selected {len(cnot_pairs)} CNOT pairs (vs 15 all-to-all): {cnot_pairs}")
    for desc in describe_cnot_pairs(cnot_pairs, corr_df):
        print(
            f"  q{desc['control_qubit']}({desc['feature_a']}) <-> "
            f"q{desc['target_qubit']}({desc['feature_b']}): r={desc['correlation']:+.3f}"
        )

    # Verify small-sample and constant-feature safety fallbacks.
    tiny_corr = fraud_correlation_matrix(X_fraud.iloc[:3])
    tiny_pairs = select_cnot_pairs(tiny_corr, k=DEFAULT_NUM_CORRELATION_CNOTS)
    print(f"Small-sample fallback (n=3): is_stable={tiny_corr.attrs['stability']['is_stable']}, pairs={tiny_pairs}")

    const_df = X_fraud.copy()
    const_df[top6[0]] = 1.0
    const_corr = fraud_correlation_matrix(const_df)
    print(
        f"Zero-variance check: is_stable={const_corr.attrs['stability']['is_stable']}, "
        f"zero_var={const_corr.attrs['stability']['zero_variance_features']}"
    )

    # Verify plot saving and integration into circuit.py
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = plot_correlation_graph(
            corr_df,
            cnot_pairs,
            output_path=Path(tmpdir) / "synthetic_correlation_graph.png",
            is_synthetic=True,
        )
        print(f"Saved synthetic correlation graph image ({img_path.stat().st_size} bytes)")

    qnode = build_quantum_circuit(entanglement="correlation", correlation_pairs=cnot_pairs)
    summary = get_circuit_summary(entanglement="correlation", correlation_pairs=cnot_pairs)
    print(
        f"Stage 2 -> Stage 3 circuit verified: QNode={qnode.device.name}, "
        f"CNOTs={summary['total_cnot_count']}, Est. depth={summary['estimated_depth']}"
    )


if __name__ == "__main__":
    _run_synthetic_dev_demo()
