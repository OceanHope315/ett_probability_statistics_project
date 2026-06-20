"""Project-wide configuration."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
REPORTS_DIR = OUTPUT_DIR / "reports"

DATASETS = {
    "ETTh1": DATA_DIR / "ETTh1.csv",
    "ETTh2": DATA_DIR / "ETTh2.csv",
}

TARGET_COLUMN = "OT"
LOAD_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
REQUIRED_COLUMNS = ["date", *LOAD_COLUMNS, TARGET_COLUMN]

MODEL1_FEATURES = [
    *LOAD_COLUMNS,
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_daytime",
    "trend",
]

MODEL2_FEATURES = [*MODEL1_FEATURES, "OT_lag1", "OT_lag24"]

ALPHA = 0.05
TRAIN_RATIO = 0.70
