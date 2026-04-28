"""Feature engineering utilities for the bike counters project."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_input(X: pd.DataFrame) -> pd.DataFrame:
    """Validate input data and ensure the date column is usable."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("encode_dates expects a pandas.DataFrame as input.")

    if "date" not in X.columns:
        raise ValueError("Input dataframe must contain a 'date' column.")

    X = X.copy()
    X["date"] = pd.to_datetime(X["date"], errors="coerce")

    if X["date"].isna().any():
        raise ValueError(
            "Some values in the 'date' column could not be parsed as datetimes."
        )

    return X


def encode_dates(X: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and cyclical features from the date column.

    This function is designed to be used inside a scikit-learn
    FunctionTransformer and must live in a stable Python module so that
    joblib/pickle can reload it later.
    """
    X = _validate_input(X)

    features = X.copy()

    features["year"] = features["date"].dt.year
    features["month"] = features["date"].dt.month
    features["day"] = features["date"].dt.day
    features["hour"] = features["date"].dt.hour
    features["day_of_week"] = features["date"].dt.dayofweek
    features["week_of_year"] = features["date"].dt.isocalendar().week.astype(int)

    features["is_weekend"] = (features["day_of_week"] >= 5).astype(int)

    features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24)
    features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24)

    features["month_sin"] = np.sin(2 * np.pi * features["month"] / 12)
    features["month_cos"] = np.cos(2 * np.pi * features["month"] / 12)

    features["day_of_week_sin"] = np.sin(2 * np.pi * features["day_of_week"] / 7)
    features["day_of_week_cos"] = np.cos(2 * np.pi * features["day_of_week"] / 7)

    return features.drop(columns=["date"])


def build_features(X: pd.DataFrame) -> pd.DataFrame:
    """Alias kept for readability in the rest of the project."""
    return encode_dates(X)