"""Matplotlib figures for statistical analysis outputs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_current_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_weekly_mean_ot(datasets: dict[str, pd.DataFrame], path: Path) -> None:
    plt.figure(figsize=(10, 5))
    for dataset, df in datasets.items():
        weekly = df.set_index("date")["OT"].resample("W").mean()
        plt.plot(weekly.index, weekly.values, label=dataset)
    plt.title("Weekly Mean of Transformer Oil Temperature")
    plt.xlabel("Date")
    plt.ylabel("Weekly mean OT")
    plt.legend()
    plt.grid(alpha=0.3)
    _save_current_figure(path)


def plot_histograms(datasets: dict[str, pd.DataFrame], path: Path) -> None:
    plt.figure(figsize=(9, 5))
    for dataset, df in datasets.items():
        plt.hist(df["OT"].dropna(), bins=40, alpha=0.5, density=True, label=dataset)
    plt.title("Distribution of Transformer Oil Temperature")
    plt.xlabel("OT")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(alpha=0.3)
    _save_current_figure(path)


def plot_empirical_cdf(datasets: dict[str, pd.DataFrame], path: Path) -> None:
    plt.figure(figsize=(9, 5))
    for dataset, df in datasets.items():
        values = np.sort(df["OT"].dropna().to_numpy())
        probabilities = np.arange(1, len(values) + 1) / len(values)
        plt.plot(values, probabilities, label=dataset)
    plt.title("Empirical CDF of Transformer Oil Temperature")
    plt.xlabel("OT")
    plt.ylabel("Empirical cumulative probability")
    plt.legend()
    plt.grid(alpha=0.3)
    _save_current_figure(path)


def plot_average_by_hour(datasets: dict[str, pd.DataFrame], path: Path) -> None:
    plt.figure(figsize=(9, 5))
    for dataset, df in datasets.items():
        hourly = df.groupby("hour")["OT"].mean()
        plt.plot(hourly.index, hourly.values, marker="o", label=dataset)
    plt.title("Average OT by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("Average OT")
    plt.xticks(range(24))
    plt.legend()
    plt.grid(alpha=0.3)
    _save_current_figure(path)


def plot_correlations(correlation_df: pd.DataFrame, path: Path) -> None:
    pivot = correlation_df.pivot(
        index="variable",
        columns="dataset",
        values="pearson_correlation_with_OT",
    )
    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.75)
    ax.set_title("Pearson Correlation with OT")
    ax.set_xlabel("Load variable")
    ax.set_ylabel("Correlation coefficient")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    _save_current_figure(path)


def plot_model2_predictions(predictions: dict[str, pd.DataFrame], figures_dir: Path) -> None:
    for dataset, prediction_df in predictions.items():
        first_week = prediction_df.head(24 * 7)
        plt.figure(figsize=(11, 5))
        plt.plot(first_week["date"], first_week["OT"], label="Actual OT", linewidth=2)
        plt.plot(first_week["date"], first_week["predicted_OT"], label="Predicted OT", linewidth=2)
        plt.title(f"{dataset} Model 2: Actual vs Predicted OT")
        plt.xlabel("Date")
        plt.ylabel("OT")
        plt.legend()
        plt.grid(alpha=0.3)
        _save_current_figure(figures_dir / f"{dataset}_actual_vs_predicted_model2.png")


def generate_all_figures(
    datasets: dict[str, pd.DataFrame],
    correlation_df: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    figures_dir: Path,
) -> None:
    """Generate every required figure."""
    plot_weekly_mean_ot(datasets, figures_dir / "weekly_mean_ot.png")
    plot_histograms(datasets, figures_dir / "ot_histograms.png")
    plot_empirical_cdf(datasets, figures_dir / "empirical_cdf_ot.png")
    plot_average_by_hour(datasets, figures_dir / "average_ot_by_hour.png")
    plot_correlations(correlation_df, figures_dir / "pearson_correlation_with_ot.png")
    plot_model2_predictions(predictions, figures_dir)
