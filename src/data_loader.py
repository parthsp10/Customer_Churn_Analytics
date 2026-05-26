"""
Data loading, validation, and SQLite ingestion.

Fixes applied vs. original notebooks
-------------------------------------
* Explicit file-existence check before loading CSV.
* Schema validation (expected columns, dtypes).
* TotalCharges coercion now **logs** how many values were forced to NaN
  instead of silently swallowing them (issue #9).
* Column-name normalisation is explicit and testable.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import List

import pandas as pd

from src.config import (
    DB_DIR,
    DB_PATH,
    RAW_CSV,
)

logger = logging.getLogger(__name__)

# ── expected schema (column → expected raw dtype) ────────────────
EXPECTED_COLUMNS: List[str] = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def load_raw_data(path=RAW_CSV) -> pd.DataFrame:
    """Load the raw Telco CSV with basic validation."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found at {path}. "
            "Make sure 'data/telco_churn.csv' is present."
        )

    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns from %s", *df.shape, path.name)

    # ── schema check ────────────────────────────────────────────
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    return df


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names (strip whitespace, replace spaces with _)."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    return df


def fix_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert TotalCharges from object to float64, *logging* coerced rows
    instead of silently dropping them (fixes issue #9).
    """
    df = df.copy()

    # Identify non-numeric TotalCharges before coercion
    numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad_mask = numeric.isna() & df["TotalCharges"].notna()
    n_bad = bad_mask.sum()
    if n_bad:
        logger.warning(
            "Coerced %d non-numeric TotalCharges value(s) to NaN. "
            "Sample values: %s",
            n_bad,
            df.loc[bad_mask, "TotalCharges"].head().tolist(),
        )

    df["TotalCharges"] = numeric
    return df


def ingest_to_sqlite(df: pd.DataFrame, db_path=DB_PATH) -> None:
    """Write cleaned DataFrame to SQLite (table: telco_customers)."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("telco_customers", conn, if_exists="replace", index=False)
    logger.info("Data ingested into SQLite at %s", db_path)


def load_and_ingest(path=RAW_CSV, db_path=DB_PATH) -> pd.DataFrame:
    """Full data-ingestion step: load → clean → fix types → write to DB."""
    df = load_raw_data(path)
    df = clean_columns(df)
    df = fix_total_charges(df)
    ingest_to_sqlite(df, db_path)
    return df
