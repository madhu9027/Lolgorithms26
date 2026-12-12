"""Stage-2 feature bottleneck selection for Q-Triage.

Selects the ``k=6`` most important eligible anonymized features (``V1``–``V28``)
from a fitted XGBoost model so they can be encoded into the 6-qubit HQNN.

Leakage & naming safeguards:
- Selection uses a model fitted strictly on training-fold data (never test rows).
- ``Class`` is strictly forbidden as an input feature; if detected in the
  model's feature list, a ``ValueError`` is raised immediately.
- Only anonymized PCA features named ``V1`` through ``V28`` are eligible
  (``Time`` and ``Amount`` are excluded from the 6-qubit quantum bottleneck).
- Never invent real-world meanings for ``V1``–``V28``.
- Pure and stateless so it can be called inside every cross-validation fold.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.quantum.circuit import NUM_QUBITS

# ---------------------------------------------------------------------------
# TEMPORARY CONSTANTS — will later come from src/config.py
# ---------------------------------------------------------------------------
DEFAULT_TOP_K_FEATURES: int = NUM_QUBITS  # 6 features -> 6 qubits
TARGET_COLUMN_NAME: str = "Class"
ELIGIBLE_V_FEATURES: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
_V_FEATURE_PATTERN = re.compile(r"^V([1-9]|1[0-9]|2[0-8])$")


def is_eligible_v_feature(name: str) -> bool:
    """Return True if ``name`` is strictly one of the anonymized columns ``V1``–``V28``."""
    return bool(_V_FEATURE_PATTERN.match(str(name)))


def _sort_key_v_feature(item: tuple[str, float]) -> tuple[float, int]:
    """Sort descending by importance, breaking ties deterministically by V-number."""
    name, score = item
    v_index = int(name[1:]) if is_eligible_v_feature(name) else 999
    return (-float(score), v_index)


def _extract_model_importances(
    model: Any,
    feature_names: Sequence[str] | None = None,
    importance_type: str = "gain",
) -> dict[str, float]:
    """Extract ``{feature_name: importance_score}`` from a fitted XGBoost model."""
    # Unwrap scikit-learn CalibratedClassifierCV if a calibrated wrapper is passed.
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        per_fold_maps: list[dict[str, float]] = []
        for cal_clf in model.calibrated_classifiers_:
            base_est = getattr(cal_clf, "estimator", None) or getattr(
                cal_clf, "base_estimator", None
            )
            if base_est is not None:
                per_fold_maps.append(
                    _extract_model_importances(
                        base_est,
                        feature_names=feature_names,
                        importance_type=importance_type,
                    )
                )
        if not per_fold_maps:
            raise ValueError("CalibratedClassifierCV has no fitted base estimators.")
        all_names = list(per_fold_maps[0].keys())
        return {
            name: float(np.mean([fold_map[name] for fold_map in per_fold_maps]))
            for name in all_names
        }

    # Case 1: Scikit-learn wrapper (e.g., xgboost.XGBClassifier)
    if hasattr(model, "feature_importances_") and hasattr(model, "get_booster"):
        try:
            booster = model.get_booster()
        except Exception as exc:  # pragma: no cover - defensive unfitted check
            raise ValueError(
                "XGBoost model does not appear to be fitted yet. "
                "Fit the model on training data before calling select_top_features."
            ) from exc

        if feature_names is not None:
            inferred_names = [str(name) for name in feature_names]
        elif hasattr(model, "feature_names_in_"):
            inferred_names = [str(name) for name in model.feature_names_in_]
        elif booster.feature_names is not None:
            inferred_names = [str(name) for name in booster.feature_names]
        else:
            inferred_names = []
        if not inferred_names:
            raise ValueError(
                "Could not determine feature names from the XGBoost model. "
                "Fit the model on a pandas DataFrame with V1–V28 columns or pass feature_names."
            )

        booster_names = list(booster.feature_names or [])
        if booster_names == inferred_names:
            booster_scores = booster.get_score(importance_type=importance_type)
            if booster_scores:
                return {
                    str(name): float(booster_scores.get(str(name), 0.0))
                    for name in inferred_names
                }

        importances = np.asarray(model.feature_importances_, dtype=float)
        if len(importances) != len(inferred_names):
            raise ValueError(
                f"Length mismatch between feature_names ({len(inferred_names)}) "
                f"and feature_importances_ ({len(importances)})."
            )
        return {str(name): float(score) for name, score in zip(inferred_names, importances)}

    # Case 2: Raw xgboost.Booster
    if hasattr(model, "get_score") and hasattr(model, "feature_names"):
        inferred_names = (
            list(feature_names)
            if feature_names is not None
            else list(model.feature_names or [])
        )
        if not inferred_names:
            raise ValueError(
                "Booster has no feature_names. Pass feature_names explicitly."
            )
        booster_scores = model.get_score(importance_type=importance_type)
        return {
            str(name): float(booster_scores.get(str(name), 0.0))
            for name in inferred_names
        }

    raise TypeError(
        "Expected a fitted XGBoost model (XGBClassifier, Booster, or calibrated wrapper), "
        f"got {type(model).__name__}."
    )


def select_top_features_with_scores(
    model: Any,
    k: int = DEFAULT_TOP_K_FEATURES,
    feature_names: Sequence[str] | None = None,
    importance_type: str = "gain",
) -> tuple[list[str], dict[str, float]]:
    """Select the top ``k`` eligible ``V1``–``V28`` features and return their scores.

    Intended to be called on a model fitted strictly on a training partition or
    a single cross-validation training fold.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    raw_importances = _extract_model_importances(
        model=model,
        feature_names=feature_names,
        importance_type=importance_type,
    )

    if TARGET_COLUMN_NAME in raw_importances:
        raise ValueError(
            f"Data leakage detected: target column '{TARGET_COLUMN_NAME}' must "
            "never be included among the XGBoost input features."
        )

    eligible_scores = {
        name: score
        for name, score in raw_importances.items()
        if is_eligible_v_feature(name)
    }

    if len(eligible_scores) < k:
        raise ValueError(
            f"Requested top {k} eligible features (V1–V28), but the model only "
            f"contains {len(eligible_scores)} eligible V-features: "
            f"{sorted(eligible_scores.keys())}."
        )

    ranked = sorted(eligible_scores.items(), key=_sort_key_v_feature)
    selected = [name for name, _ in ranked[:k]]
    selected_scores = {name: float(score) for name, score in ranked[:k]}
    return selected, selected_scores


def select_top_features(
    model: Any,
    k: int = DEFAULT_TOP_K_FEATURES,
    feature_names: Sequence[str] | None = None,
    importance_type: str = "gain",
) -> list[str]:
    """Return the ``k`` most important eligible ``V1``–``V28`` feature names.

    Args:
        model: Fitted XGBoost model trained on training data only.
        k: Number of features to select (default 6, matching the 6 qubits).
        feature_names: Optional explicit feature names when the model was fitted
            on an array without column names.
        importance_type: XGBoost booster importance metric (default ``"gain"``).

    Returns:
        Ordered list of ``k`` feature names from ``V1``–``V28`` (most important first).
    """
    selected, _ = select_top_features_with_scores(
        model=model,
        k=k,
        feature_names=feature_names,
        importance_type=importance_type,
    )
    return selected


def extract_selected_features(
    X: pd.DataFrame,
    selected_features: Sequence[str],
) -> pd.DataFrame:
    """Slice ``X`` cleanly to ``selected_features``, rejecting ``Class`` if requested."""
    if TARGET_COLUMN_NAME in selected_features:
        raise ValueError(
            f"Target column '{TARGET_COLUMN_NAME}' cannot be extracted as a feature."
        )
    invalid = [col for col in selected_features if not is_eligible_v_feature(col)]
    if invalid:
        raise ValueError(
            f"Only V1–V28 features are permitted in the quantum bottleneck, got {invalid}."
        )
    missing = [col for col in selected_features if col not in X.columns]
    if missing:
        raise KeyError(f"Missing selected features in input DataFrame: {missing}")
    return X.loc[:, list(selected_features)].copy()
