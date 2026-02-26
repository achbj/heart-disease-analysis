"""Download the UCI Heart Disease (Cleveland) dataset and load into DuckDB."""

import os
from dataclasses import dataclass

import duckdb
import pandas as pd
import requests

from config import DB_PATH, RAW_DIR

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target",
]


@dataclass(frozen=True)
class IngestConfig:
    url: str = DATA_URL
    random_state: int = 42


def download_dataset(url: str, dest_path: str) -> pd.DataFrame:
    """Download the CSV from UCI and return as DataFrame."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    if os.path.exists(dest_path):
        print(f"Raw file already exists: {dest_path}")
        df = pd.read_csv(dest_path, na_values=["?"])
        return df

    print(f"Downloading from {url} ...")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    # The UCI file has no header and uses "?" for missing values
    with open(dest_path, "w") as f:
        f.write(",".join(COLUMN_NAMES) + "\n")
        f.write(resp.text)

    df = pd.read_csv(dest_path, na_values=["?"])
    return df


def save_raw_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def ingest_to_duckdb(df: pd.DataFrame, db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    con = duckdb.connect(db_path)
    con.execute("CREATE OR REPLACE TABLE heart AS SELECT * FROM df")
    con.execute(
        "CREATE OR REPLACE VIEW heart_summary AS "
        "SELECT target, COUNT(*) AS n FROM heart GROUP BY target"
    )
    con.close()


def main() -> None:
    cfg = IngestConfig()
    raw_csv_path = os.path.join(RAW_DIR, "heart.csv")

    df = download_dataset(cfg.url, raw_csv_path)

    # Binarize target: 0 = no disease, 1+ = disease
    df["target"] = (df["target"] > 0).astype(int)

    # Re-save the cleaned raw CSV
    save_raw_csv(df, raw_csv_path)
    ingest_to_duckdb(df, DB_PATH)

    disease_rate = df["target"].mean()
    print(f"Loaded {len(df):,} rows")
    print(f"Raw CSV: {raw_csv_path}")
    print(f"DuckDB: {DB_PATH}")
    print(f"Disease rate: {disease_rate:.3f}")


if __name__ == "__main__":
    main()
