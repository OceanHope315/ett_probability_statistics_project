"""Empirical probability analysis for OT as a random variable."""

from __future__ import annotations

import pandas as pd


def compute_probability_states(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute empirical probabilities for high, low, and normal states."""
    rows = []
    for dataset, df in datasets.items():
        ot = df["OT"].dropna()
        n = len(ot)
        mean = ot.mean()
        std = ot.std(ddof=1)
        high_threshold = mean + std
        low_threshold = mean - std

        rows.append(
            {
                "dataset": dataset,
                "n": n,
                "sample_mean": mean,
                "sample_std": std,
                "high_threshold_mean_plus_1s": high_threshold,
                "low_threshold_mean_minus_1s": low_threshold,
                "p_high": float((ot > high_threshold).sum() / n),
                "p_low": float((ot < low_threshold).sum() / n),
                "p_within_1s": float(((ot >= low_threshold) & (ot <= high_threshold)).sum() / n),
                "p_within_2s": float(((ot >= mean - 2 * std) & (ot <= mean + 2 * std)).sum() / n),
            }
        )
    return pd.DataFrame(rows)
