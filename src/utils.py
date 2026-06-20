"""Small shared helper functions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def ensure_output_dirs(*directories: Path) -> None:
    """Create output directories when they do not already exist."""
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as CSV with a stable UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def format_p_value(p_value: float) -> str:
    """Format p-values for readable reports."""
    if p_value < 0.001:
        return "< 0.001"
    return f"{p_value:.4f}"
