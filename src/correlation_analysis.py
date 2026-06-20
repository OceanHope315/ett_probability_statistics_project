"""Correlation analysis between OT and load variables."""

from __future__ import annotations

import pandas as pd

from config import LOAD_COLUMNS


def compute_correlations(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute Pearson correlations between OT and load variables."""
    rows = []
    for dataset, df in datasets.items():
        for variable in LOAD_COLUMNS:
            rows.append(
                {
                    "dataset": dataset,
                    "variable": variable,
                    "pearson_correlation_with_OT": df[[variable, "OT"]].corr(method="pearson").iloc[0, 1],
                }
            )
    return pd.DataFrame(rows)
