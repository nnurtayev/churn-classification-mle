# src/data/load_data.py
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # goes up to project root


def get_raw_data_path() -> Path:
    return PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def load_raw_data() -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset.
    Uses read_csv because our file is .csv (CSV),
    not CSV as in the original tutorial.
    """
    data_path = get_raw_data_path()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    # sheet_name=None if multiple sheets; assuming first sheet here
    df = pd.read_csv(data_path)
    return df
