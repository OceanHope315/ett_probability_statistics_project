"""Descriptive statistics and confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_descriptive_statistics(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute numerical characteristics of OT for each dataset."""
    rows = []
    for dataset, df in datasets.items():
        ot = df["OT"].dropna()
        rows.append(
            {
                "dataset": dataset,
                "n": len(ot),
                "mean": ot.mean(),
                "standard_deviation": ot.std(ddof=1),
                "minimum": ot.min(),
                "Q1": ot.quantile(0.25),
                "median": ot.median(),
                "Q3": ot.quantile(0.75),
                "maximum": ot.max(),
                "unbiased_sample_variance": ot.var(ddof=1),
            }
        )
    return pd.DataFrame(rows)


def compute_confidence_intervals(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute 95% CLT confidence intervals for the population mean of OT."""
    rows = []
    for dataset, df in datasets.items():
        ot = df["OT"].dropna()
        n = len(ot)
        mean = ot.mean()
        std = ot.std(ddof=1)
        standard_error = std / np.sqrt(n)
        margin = 1.96 * standard_error
        rows.append(
            {
                "dataset": dataset,
                "n": n,
                "sample_mean": mean,
                "sample_standard_deviation": std,
                "standard_error": standard_error,
                "lower_bound": mean - margin,
                "upper_bound": mean + margin,
            }
        )
    return pd.DataFrame(rows)
