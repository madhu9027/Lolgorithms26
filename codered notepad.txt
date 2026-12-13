import numpy as np
import pandas as pd
import shap
import xgboost

X = pd.DataFrame(
    np.random.randn(1000, 5),
    columns=[f"V{i}" for i in range(1, 6)],
)
y = (X["V1"] + X["V2"] > 1).astype(int)

model = xgboost.XGBClassifier().fit(X, y)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X.iloc[:1])
raw_margin = model.predict(X.iloc[:1], output_margin=True)

print("Expected base value (log-odds):", explainer.expected_value)
print("Sum of SHAP values:", shap_values.sum())
print("Raw margin (log-odds):", raw_margin)
print("Matches raw margin:", bool(np.isclose(explainer.expected_value + shap_values.sum(), raw_margin)))