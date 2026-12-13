import numpy as np


def compute_brier_score(y_true, probs) -> float:
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return float(np.mean((p_arr - y_arr) ** 2))


def compute_calibration_curve(y_true, probs, n_bins: int = 10) -> list[dict]:
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    curve = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(np.sum(mask))
        if count > 0:
            curve.append(
                {
                    "bin": i,
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": count,
                    "mean_pred": float(np.mean(p_arr[mask])),
                    "emp_pos_rate": float(np.mean(y_arr[mask])),
                }
            )
    return curve


def fit_isotonic_calibrator(raw_probs, y_true) -> dict:
    p_arr = np.asarray(raw_probs, dtype=float)
    y_arr = np.asarray(y_true, dtype=float)
    order = np.argsort(p_arr, kind="mergesort")
    x_sorted = p_arr[order]
    y_sorted = y_arr[order]

    # Pool Adjacent Violators Algorithm (PAVA) for non-decreasing calibration
    blocks = []
    for x_val, y_val in zip(x_sorted, y_sorted):
        blocks.append({"sum_y": float(y_val), "count": 1, "min_x": float(x_val), "max_x": float(x_val)})
        while len(blocks) >= 2:
            prev_mean = blocks[-2]["sum_y"] / blocks[-2]["count"]
            curr_mean = blocks[-1]["sum_y"] / blocks[-1]["count"]
            if prev_mean > curr_mean:
                merged = {
                    "sum_y": blocks[-2]["sum_y"] + blocks[-1]["sum_y"],
                    "count": blocks[-2]["count"] + blocks[-1]["count"],
                    "min_x": blocks[-2]["min_x"],
                    "max_x": blocks[-1]["max_x"],
                }
                blocks[-2:] = [merged]
            else:
                break

    xs = np.array([0.5 * (b["min_x"] + b["max_x"]) for b in blocks], dtype=float)
    ys = np.array([np.clip(b["sum_y"] / b["count"], 0.0, 1.0) for b in blocks], dtype=float)
    return {"method": "isotonic", "xs": xs, "ys": ys}


def select_best_calibrator(raw_val_probs, y_val, sigmoid_calibrator: dict, n_bins: int = 10) -> tuple[dict, dict]:
    from src.classical.xgboost_model import apply_calibrator

    iso_calibrator = fit_isotonic_calibrator(raw_val_probs, y_val)
    sig_probs = apply_calibrator(raw_val_probs, sigmoid_calibrator)
    iso_probs = apply_calibrator(raw_val_probs, iso_calibrator)

    sig_brier = compute_brier_score(y_val, sig_probs)
    iso_brier = compute_brier_score(y_val, iso_probs)

    sig_curve = compute_calibration_curve(y_val, sig_probs, n_bins=n_bins)
    iso_curve = compute_calibration_curve(y_val, iso_probs, n_bins=n_bins)

    if iso_brier < sig_brier:
        winner = iso_calibrator
        winner_name = "isotonic"
    else:
        winner = sigmoid_calibrator
        winner_name = "sigmoid"

    report = {
        "winner": winner_name,
        "sigmoid_brier": sig_brier,
        "isotonic_brier": iso_brier,
        "sigmoid_curve": sig_curve,
        "isotonic_curve": iso_curve,
    }
    return winner, report
