"""Load data from DuckDB, clean, encode, and split into train/test."""

import os
from dataclasses import dataclass

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DB_PATH, PROCESSED_DIR


@dataclass(frozen=True)
class PreprocessConfig:
    test_size: float = 0.2
    random_state: int = 42
    target_col: str = "target"


CATEGORICAL_COLS = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_from_duckdb(db_path: str) -> pd.DataFrame:
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute("SELECT * FROM heart").fetchdf()
    con.close()
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing numeric with median
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical with indicator value
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(-1)
        df[col] = df[col].astype(str)

    df["target"] = df["target"].astype(int)

    return df


def split_and_save(df: pd.DataFrame, cfg: PreprocessConfig) -> tuple[str, str]:
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train_df, test_df = train_test_split(
        df,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=df[cfg.target_col],
    )

    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_path, test_path


def main() -> None:
    cfg = PreprocessConfig()

    df = load_from_duckdb(DB_PATH)
    df = basic_cleaning(df)

    train_path, test_path = split_and_save(df, cfg)

    print(f"Loaded {len(df):,} rows from DuckDB")
    print(f"Train: {train_path} ({len(pd.read_csv(train_path)):,} rows)")
    print(f"Test:  {test_path} ({len(pd.read_csv(test_path)):,} rows)")


if __name__ == "__main__":
    main()
