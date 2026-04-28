"""Evaluation metrics for regression models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return the metrics used to compare model performance.

    Parameters:
        y_true:
            Ground-truth target values.
        y_pred:
            Predicted target values.

    Returns:
        dict[str, float]:
            A dictionary of regression metrics with stable names.
    """
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)

    if y_true_array.shape != y_pred_array.shape:
        raise ValueError(
            "y_true and y_pred must have the same shape. "
            f"Got {y_true_array.shape} and {y_pred_array.shape}."
        )

    rmse = mean_squared_error(y_true_array, y_pred_array, squared=False)
    mae = mean_absolute_error(y_true_array, y_pred_array)
    r2 = r2_score(y_true_array, y_pred_array)

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }