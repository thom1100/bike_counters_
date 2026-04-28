"""Student-owned dataset loading contract.

Students must implement ``load_dataset_split`` so that ``scripts/main.py`` can
evaluate every configured model on the same test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_FILE = DATA_DIR / "train.parquet"


def _get_train_path() -> Path:
    """Return the expected path to the training parquet file."""
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}\n"
            "Expected location: <project_root>/data/train.parquet"
        )
    return TRAIN_FILE


def _load_train_dataframe() -> pd.DataFrame:
    """Load the raw training dataframe."""
    df = pd.read_parquet(_get_train_path())

    if "date" not in df.columns:
        raise ValueError(
            "The training dataframe must contain a 'date' column."
        )

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if df["date"].isna().any():
        raise ValueError(
            "Some values in the 'date' column could not be parsed as datetimes."
        )

    return df.sort_values("date").reset_index(drop=True)


def _build_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract features and target.

    Target priority:
    1. 'bike_log_count' if already available
    2. 'log_bike_count' if already available
    3. log1p('bike_count') otherwise

    The returned target is always named 'bike_log_count' for consistency.
    """
    df = df.copy()

    if "bike_log_count" in df.columns:
        y = df["bike_log_count"].copy()
        target_cols_to_drop = ["bike_log_count"]

    elif "log_bike_count" in df.columns:
        y = df["log_bike_count"].copy()
        target_cols_to_drop = ["log_bike_count"]

    elif "bike_count" in df.columns:
        y = np.log1p(df["bike_count"]).rename("bike_log_count")
        target_cols_to_drop = ["bike_count"]

    else:
        raise ValueError(
            "No target column found. Expected one of: "
            "'bike_log_count', 'log_bike_count', or 'bike_count'."
        )

    y = y.rename("bike_log_count")

    columns_to_drop = list(target_cols_to_drop)

    # Drop leakage-prone identifier if it exists and is not meant to be a feature.
    # Keep this conservative: 'Id' is useful for Kaggle submissions but usually not
    # for training/evaluation in local scripts.
    if "Id" in df.columns:
        columns_to_drop.append("Id")

    X = df.drop(columns=columns_to_drop, errors="ignore")

    return X, y


def _temporal_split(
    X: pd.DataFrame,
    y: pd.Series,
    delta_threshold: str = "30 days",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a temporal train/test split.

    The most recent period is used as the test set.
    """
    if "date" not in X.columns:
        raise ValueError("X must contain a 'date' column for temporal splitting.")

    cutoff_date = X["date"].max() - pd.Timedelta(delta_threshold)
    train_mask = X["date"] <= cutoff_date

    if train_mask.all() or (~train_mask).all():
        raise ValueError(
            "Temporal split failed: one of the splits is empty. "
            "Check the date range in the dataset."
        )

    X_train = X.loc[train_mask].reset_index(drop=True)
    X_test = X.loc[~train_mask].reset_index(drop=True)
    y_train = y.loc[train_mask].reset_index(drop=True)
    y_test = y.loc[~train_mask].reset_index(drop=True)

    return X_train, X_test, y_train, y_test


def load_dataset_split() -> tuple[Any, Any, Any, Any]:
    """Return the dataset split used for model evaluation.

    Returns:
        tuple:
            (X_train, X_test, y_train, y_test)

    Notes:
    - The split is temporal, not random.
    - The target returned is a log-transformed bike count when necessary.
    - The 'date' column is preserved in X because downstream pipelines often
      build time-based features from it.
    """
    df = _load_train_dataframe()
    X, y = _build_target(df)
    return _temporal_split(X, y)