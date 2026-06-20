"""Data loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import REQUIRED_COLUMNS


def load_dataset(path: Path) -> pd.DataFrame:
    """Load one ETTh CSV file, validate required columns, and sort by date."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing data file: {path}. Place the CSV file in the data/ folder."
        )

    df = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        bad_count = int(df["date"].isna().sum())
        raise ValueError(f"{path.name} contains {bad_count} invalid date values.")

    numeric_columns = [column for column in REQUIRED_COLUMNS if column != "date"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df.sort_values("date").reset_index(drop=True)


def load_all_datasets(dataset_paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    """Load all configured datasets."""
    return {name: load_dataset(path) for name, path in dataset_paths.items()}


def missing_value_summary(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return missing-value counts by dataset and column."""
    rows = []
    for dataset, df in datasets.items():
        for column, missing_count in df.isna().sum().items():
            rows.append(
                {
                    "dataset": dataset,
                    "column": column,
                    "missing_count": int(missing_count),
                    "missing_rate": float(missing_count / len(df)),
                }
            )
    return pd.DataFrame(rows)
