"""Method-of-moments and maximum-likelihood estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_parameter_estimates(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Estimate normal-distribution parameters for OT."""
    rows = []
    for dataset, df in datasets.items():
        ot = df["OT"].dropna()
        mean = ot.mean()
        sigma2_n = float(((ot - mean) ** 2).sum() / len(ot))
        rows.append(
            {
                "dataset": dataset,
                "n": len(ot),
                "mu_hat_MME": mean,
                "sigma2_hat_MME": sigma2_n,
                "mu_hat_MLE": mean,
                "sigma2_hat_MLE": sigma2_n,
                "sigma_hat_MLE": float(np.sqrt(sigma2_n)),
            }
        )
    return pd.DataFrame(rows)
