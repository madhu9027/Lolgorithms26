import numpy as np
import pandas as pd
import shap

EXPLAINABILITY_NOTE = (
    "SHAP values explain XGBoost raw margin (log-odds) only—not the quantum "
    "simulation—and are not proof of real-world causation."
)


class FraudShapExplainer:
    """Beginner-friendly wrapper around shap.TreeExplainer for an XGBoost model."""

    def __init__(self, model, background_df: pd.DataFrame):
        if background_df is None or background_df.empty:
            raise ValueError("background_df must be a non-empty training DataFrame.")
        self.model = model
        self.feature_names = list(background_df.columns)
        self.explainer = shap.TreeExplainer(model, data=background_df)
        self.output_space = "log-odds (margin)"

    @staticmethod
    def _extract_positive_class_array(values, n_features: int) -> np.ndarray:
        arr = np.asarray(values)
        if isinstance(values, list):
            arr = np.asarray(values[-1])
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        if arr.ndim == 1:
            arr = arr.reshape(-1, n_features)
        return arr

    @staticmethod
    def _extract_base_value(expected_value) -> float:
        arr = np.asarray(expected_value)
        if arr.ndim == 0:
            return float(arr)
        return float(arr.reshape(-1)[-1])

    def explain_transaction(self, row: pd.Series | dict, top_k: int = 4) -> dict:
        k = max(3, min(5, int(top_k)))

        if isinstance(row, dict):
            row_df = pd.DataFrame([row])[self.feature_names]
        elif isinstance(row, pd.Series):
            row_df = row[self.feature_names].to_frame().T
        else:
            raise TypeError("row must be a pandas Series or a dict of feature values.")

        shap_vals = self._extract_positive_class_array(
            self.explainer.shap_values(row_df), n_features=len(self.feature_names)
        )[0]
        base_val = self._extract_base_value(self.explainer.expected_value)
        raw_margin = float(
            np.asarray(self.model.predict(row_df, output_margin=True)).reshape(-1)[-1]
        )

        ranked_indices = np.argsort(np.abs(shap_vals))[::-1][:k]
        top_features = []
        for idx in ranked_indices:
            val = float(shap_vals[idx])
            top_features.append(
                {
                    "feature": self.feature_names[idx],
                    "value": float(row_df.iloc[0, idx]),
                    "shap_value_log_odds": val,
                    "direction": "toward fraud" if val >= 0 else "away from fraud",
                }
            )

        return {
            "output_space": self.output_space,
            "base_value_log_odds": base_val,
            "raw_margin_log_odds": raw_margin,
            "matches_additivity": bool(
                np.isclose(base_val + shap_vals.sum(), raw_margin, atol=1e-4)
            ),
            "top_features": top_features,
            "disclaimer": EXPLAINABILITY_NOTE,
        }

    def explain_global(self, sample_df: pd.DataFrame | None = None, top_k: int = 10) -> dict:
        df = (
            sample_df[self.feature_names]
            if sample_df is not None
            else pd.DataFrame(np.asarray(self.explainer.data), columns=self.feature_names)
        )
        shap_vals = self._extract_positive_class_array(
            self.explainer.shap_values(df), n_features=len(self.feature_names)
        )
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        order = np.argsort(mean_abs)[::-1][: min(top_k, len(self.feature_names))]

        ranked = [
            {
                "feature": self.feature_names[i],
                "mean_abs_shap_log_odds": float(mean_abs[i]),
            }
            for i in order
        ]
        return {
            "output_space": self.output_space,
            "rows_explained": int(len(df)),
            "global_importance": ranked,
            "disclaimer": EXPLAINABILITY_NOTE,
        }
