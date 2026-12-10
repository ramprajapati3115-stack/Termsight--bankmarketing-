"""Data loading and cleaning (no learned statistics here -> nothing can leak)."""
from __future__ import annotations

import pandas as pd

from . import config


def load_raw(path=config.DATA_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python download_data.py` first "
            "(it fetches bank-additional.csv from the UCI repository)."
        )
    df = pd.read_csv(path, sep=";")
    expected = set(config.MODEL_FEATURES + config.LEAKAGE_COLUMNS + [config.TARGET])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate rows and the leakage column. Returns (df, log of what was done)."""
    log = {"rows_in": int(len(df))}
    dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["exact_duplicates_dropped"] = dupes
    df = df.drop(columns=[c for c in config.LEAKAGE_COLUMNS if c in df.columns])
    log["dropped_leakage_columns"] = list(config.LEAKAGE_COLUMNS)
    log["rows_out"] = int(len(df))
    return df, log


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[config.MODEL_FEATURES].copy()
    y = (df[config.TARGET].astype(str).str.strip().str.lower() == config.POSITIVE_LABEL).astype(int)
    return X, y
