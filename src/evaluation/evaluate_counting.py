"""Separate counting-error metrics and density-bucket analysis (Milestone 2)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

DENSITY_BINS = [-1, 50, 100, 150, 200, 300, np.inf]
DENSITY_LABELS = ["0-50", "51-100", "101-150", "151-200", "201-300", "300+"]


def compute_counting_metrics(
    y_true: Sequence[int | float],
    y_pred: Sequence[int | float],
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, signed bias, exact match, and within-1/within-5 rates."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if len(true_arr) == 0:
        raise ValueError("Cannot compute counting metrics on empty inputs.")
    if len(true_arr) != len(pred_arr):
        raise ValueError("y_true and y_pred must have the same length.")

    diff = pred_arr - true_arr
    abs_err = np.abs(diff)
    nonzero = true_arr > 0
    mape = float(np.mean(abs_err[nonzero] / true_arr[nonzero]) * 100.0) if nonzero.any() else 0.0

    return {
        "images": int(len(true_arr)),
        "mae": round(float(np.mean(abs_err)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff**2))), 4),
        "mape_pct": round(mape, 4),
        "mean_bias": round(float(np.mean(diff)), 4),
        "exact_match_rate": round(float(np.mean(abs_err == 0)), 4),
        "within_1_rate": round(float(np.mean(abs_err <= 1)), 4),
        "within_5_rate": round(float(np.mean(abs_err <= 5)), 4),
    }


def counting_error_by_density(
    y_true: Sequence[int | float],
    y_pred: Sequence[int | float],
) -> pd.DataFrame:
    """Break down counting errors across shelf density groups (`0-50` up to `300+`)."""
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    df["abs_err"] = (df["pred"] - df["true"]).abs()
    df["signed_err"] = df["pred"] - df["true"]
    df["bucket"] = pd.cut(df["true"], bins=DENSITY_BINS, labels=DENSITY_LABELS)

    rows: list[dict[str, Any]] = []
    for label in DENSITY_LABELS:
        sub = df[df["bucket"] == label]
        if len(sub) == 0:
            continue
        nonzero = sub["true"] > 0
        mape = (
            float((sub.loc[nonzero, "abs_err"] / sub.loc[nonzero, "true"]).mean() * 100.0)
            if nonzero.any()
            else 0.0
        )
        rows.append(
            {
                "density_group": label,
                "images": int(len(sub)),
                "mae": round(float(sub["abs_err"].mean()), 3),
                "rmse": round(float(np.sqrt((sub["signed_err"] ** 2).mean())), 3),
                "mape_pct": round(mape, 2),
                "mean_bias": round(float(sub["signed_err"].mean()), 3),
            }
        )
    return pd.DataFrame(rows)
