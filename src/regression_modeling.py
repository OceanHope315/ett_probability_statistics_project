"""Interpretable chronological linear-regression models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import MODEL1_FEATURES, MODEL2_FEATURES, TARGET_COLUMN, TRAIN_RATIO


def _chronological_train_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(df) * TRAIN_RATIO)
    if split_index <= 0 or split_index >= len(df):
        raise ValueError("Not enough observations to create a chronological train-test split.")
    return df.iloc[:split_index].copy(), df.iloc[split_index:].copy()


def _fit_model(
    dataset: str,
    model_name: str,
    df: pd.DataFrame,
    features: list[str],
) -> tuple[dict[str, float | str], list[dict[str, float | str]], pd.DataFrame]:
    model_df = df.dropna(subset=[*features, TARGET_COLUMN]).copy()
    train_df, test_df = _chronological_train_test_split(model_df)

    model = LinearRegression()
    model.fit(train_df[features], train_df[TARGET_COLUMN])
    predictions = model.predict(test_df[features])

    metrics = {
        "dataset": dataset,
        "model": model_name,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "test_RMSE": float(np.sqrt(mean_squared_error(test_df[TARGET_COLUMN], predictions))),
        "test_MAE": float(mean_absolute_error(test_df[TARGET_COLUMN], predictions)),
        "test_R2": float(r2_score(test_df[TARGET_COLUMN], predictions)),
    }

    coefficients = [
        {
            "dataset": dataset,
            "model": model_name,
            "feature": "intercept",
            "coefficient": float(model.intercept_),
        }
    ]
    coefficients.extend(
        {
            "dataset": dataset,
            "model": model_name,
            "feature": feature,
            "coefficient": float(coef),
        }
        for feature, coef in zip(features, model.coef_)
    )

    prediction_df = test_df[["date", TARGET_COLUMN]].copy()
    prediction_df["predicted_OT"] = predictions
    prediction_df["dataset"] = dataset
    prediction_df["model"] = model_name
    return metrics, coefficients, prediction_df


def run_regression_models(
    datasets: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fit Model 1 and Model 2 for each dataset."""
    metric_rows = []
    coefficient_rows = []
    model2_predictions = {}

    for dataset, df in datasets.items():
        metrics, coefficients, _ = _fit_model(dataset, "Model 1", df, MODEL1_FEATURES)
        metric_rows.append(metrics)
        coefficient_rows.extend(coefficients)

        metrics, coefficients, prediction_df = _fit_model(dataset, "Model 2", df, MODEL2_FEATURES)
        metric_rows.append(metrics)
        coefficient_rows.extend(coefficients)
        model2_predictions[dataset] = prediction_df

    return pd.DataFrame(metric_rows), pd.DataFrame(coefficient_rows), model2_predictions
