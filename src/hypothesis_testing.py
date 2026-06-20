"""Hypothesis tests for OT differences and hourly effects."""

from __future__ import annotations

import pandas as pd
from scipy import stats

from config import ALPHA


def _decision(p_value: float) -> str:
    return "Reject H0" if p_value < ALPHA else "Do not reject H0"


def _interpret(decision: str, evidence: str) -> str:
    if decision == "Reject H0":
        return f"At alpha={ALPHA}, the sample provides statistical evidence that {evidence}."
    return f"At alpha={ALPHA}, the sample does not provide enough statistical evidence that {evidence}."


def compute_hypothesis_tests(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Run Welch t-tests and one-way ANOVA tests."""
    rows = []

    for dataset, df in datasets.items():
        daytime = df.loc[df["is_daytime"] == 1, "OT"].dropna()
        nighttime = df.loc[df["is_daytime"] == 0, "OT"].dropna()
        statistic, p_value = stats.ttest_ind(daytime, nighttime, equal_var=False)
        decision = _decision(p_value)
        rows.append(
            {
                "dataset": dataset,
                "test_name": "Welch t-test: daytime vs nighttime OT mean",
                "H0": "Daytime and nighttime OT means are equal.",
                "mean_group_1": daytime.mean(),
                "mean_group_2": nighttime.mean(),
                "statistic": statistic,
                "p_value": p_value,
                "decision": decision,
                "interpretation": _interpret(decision, "daytime and nighttime mean OT differ"),
            }
        )

        weekday = df.loc[df["is_weekend"] == 0, "OT"].dropna()
        weekend = df.loc[df["is_weekend"] == 1, "OT"].dropna()
        statistic, p_value = stats.ttest_ind(weekday, weekend, equal_var=False)
        decision = _decision(p_value)
        rows.append(
            {
                "dataset": dataset,
                "test_name": "Welch t-test: weekday vs weekend OT mean",
                "H0": "Weekday and weekend OT means are equal.",
                "mean_group_1": weekday.mean(),
                "mean_group_2": weekend.mean(),
                "statistic": statistic,
                "p_value": p_value,
                "decision": decision,
                "interpretation": _interpret(decision, "weekday and weekend mean OT differ"),
            }
        )

        hourly_groups = [
            group["OT"].dropna().to_numpy()
            for _, group in df.groupby("hour")
            if len(group["OT"].dropna()) > 1
        ]
        statistic, p_value = stats.f_oneway(*hourly_groups)
        decision = _decision(p_value)
        rows.append(
            {
                "dataset": dataset,
                "test_name": "One-way ANOVA: hourly OT means",
                "H0": "The 24 hourly OT means are equal.",
                "mean_group_1": float("nan"),
                "mean_group_2": float("nan"),
                "statistic": statistic,
                "p_value": p_value,
                "decision": decision,
                "interpretation": _interpret(decision, "at least one hourly mean OT differs"),
            }
        )

    if {"ETTh1", "ETTh2"}.issubset(datasets):
        etth1 = datasets["ETTh1"]["OT"].dropna()
        etth2 = datasets["ETTh2"]["OT"].dropna()
        statistic, p_value = stats.ttest_ind(etth1, etth2, equal_var=False)
        decision = _decision(p_value)
        rows.append(
            {
                "dataset": "ETTh1 vs ETTh2",
                "test_name": "Welch t-test: ETTh1 vs ETTh2 OT mean",
                "H0": "ETTh1 and ETTh2 OT means are equal.",
                "mean_group_1": etth1.mean(),
                "mean_group_2": etth2.mean(),
                "statistic": statistic,
                "p_value": p_value,
                "decision": decision,
                "interpretation": _interpret(decision, "ETTh1 and ETTh2 mean OT differ"),
            }
        )

    return pd.DataFrame(rows)
