from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb


def compute_scale_pos_weight(y) -> float:
    arr = np.asarray(y)
    pos = float(np.sum(arr == 1))
    neg = float(np.sum(arr == 0))
    if pos <= 0.0:
        raise ValueError("Training labels must contain at least one positive class (1)")
    return neg / pos


def train_stage1_booster(
    X_train,
    y_train,
    X_val,
    y_val,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 25,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    random_state: int = 42,
):
    spw = compute_scale_pos_weight(y_train)
    dtrain = xgb.DMatrix(X_train, label=np.asarray(y_train, dtype=float))
    dval = xgb.DMatrix(X_val, label=np.asarray(y_val, dtype=float))
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "eta": learning_rate,
        "max_depth": max_depth,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": spw,
        "seed": random_state,
        "nthread": -1,
    }
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )
    return booster


def predict_raw_proba(booster: xgb.Booster, X) -> np.ndarray:
    dmat = xgb.DMatrix(X)
    best_iter = getattr(booster, "best_iteration", None)
    if best_iter is not None and best_iter >= 0:
        return booster.predict(dmat, iteration_range=(0, best_iter + 1))
    return booster.predict(dmat)


def fit_sigmoid_calibrator(raw_probs, y_true, max_iter: int = 50, eps: float = 1e-6) -> dict:
    p_arr = np.clip(np.asarray(raw_probs, dtype=float), eps, 1.0 - eps)
    y_arr = np.asarray(y_true, dtype=float)
    logits = np.log(p_arr / (1.0 - p_arr))
    a, b = 1.0, 0.0
    X_design = np.column_stack([logits, np.ones_like(logits)])
    n_pos = float(np.sum(y_arr > 0))
    n_neg = float(len(y_arr) - n_pos)
    y_platt = np.where(y_arr > 0, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
    for _ in range(max_iter):
        z = X_design @ np.array([a, b])
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        w = np.maximum(p * (1.0 - p), 1e-9)
        g = X_design.T @ (p - y_platt)
        H = X_design.T @ (w[:, None] * X_design) + np.eye(2) * 1e-6
        step = np.linalg.solve(H, g)
        a -= float(step[0])
        b -= float(step[1])
    return {"method": "sigmoid", "a": float(a), "b": float(b), "eps": float(eps)}


def apply_calibrator(raw_probs, calibrator: dict) -> np.ndarray:
    p_arr = np.asarray(raw_probs, dtype=float)
    method = calibrator.get("method", "sigmoid")
    if method == "sigmoid":
        eps = float(calibrator.get("eps", 1e-6))
        clipped = np.clip(p_arr, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        z = float(calibrator["a"]) * logits + float(calibrator["b"])
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    if method == "isotonic":
        return np.interp(p_arr, calibrator["xs"], calibrator["ys"])
    raise ValueError(f"Unsupported calibrator method: {method}")


def save_booster(booster: xgb.Booster, path: str = "artifacts/models/xgb_stage1.ubj") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out))
    return out


def load_booster(path: str = "artifacts/models/xgb_stage1.ubj") -> xgb.Booster:
    bst = xgb.Booster()
    bst.load_model(path)
    return bst


def save_calibrator(calibrator: dict, path: str = "artifacts/models/calibrator.joblib") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, out)
    return out


def load_calibrator(path: str = "artifacts/models/calibrator.joblib") -> dict:
    return joblib.load(path)
