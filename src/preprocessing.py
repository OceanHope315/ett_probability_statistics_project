"""Feature engineering for time-series statistical analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create hour, weekday, weekend, daytime, cyclical, trend, and lag features."""
    result = df.copy()
    result["hour"] = result["date"].dt.hour
    result["weekday"] = result["date"].dt.weekday
    result["is_weekend"] = result["weekday"].isin([5, 6]).astype(int)
    result["is_daytime"] = result["hour"].between(8, 19).astype(int)
    result["hour_sin"] = np.sin(2 * np.pi * result["hour"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["hour"] / 24)
    result["trend"] = np.arange(len(result), dtype=float)
    result["OT_lag1"] = result["OT"].shift(1)
    result["OT_lag24"] = result["OT"].shift(24)
    return result


def preprocess_all(datasets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Apply feature engineering to every dataset."""
    return {name: add_time_features(df) for name, df in datasets.items()}
