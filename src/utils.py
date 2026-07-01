from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FEATURE_COLUMNS = [
    "historical_spend",
    "recency",
    "visits",
    "discount_sensitivity",
    "category_interest",
    "is_new_user",
]


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sigmoid(values: np.ndarray | pd.Series) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def load_marketing_data(path: Path | None = None) -> pd.DataFrame:
    data_path = path or DATA_DIR / "simulated_marketing_data.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}. Run python src/generate_data.py first."
        )
    return pd.read_csv(data_path)


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLUMNS].copy()
