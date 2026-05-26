"""
Feature engineering — **leak-free** version.

Key differences from the original notebook approach
----------------------------------------------------
1.  `customerID` is **preserved** as a separate index/column so the final
    high-risk customer list is actionable (issue #20).
2.  Missing-value imputation for `TotalCharges` is done **after** the
    train/test split, using only training-set statistics (issue #5).
3.  One-hot encoding is handled via `pd.get_dummies` *per split* so the
    category set comes only from training data (issue #6).
4.  All transformations are exposed as pure functions so they're unit-testable.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    SERVICE_COLS,
    TARGET_COL,
)

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────
# 1.  Target encoding
# ────────────────────────────────────────────────────────────────────
def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Churn Yes/No → 1/0."""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    return df


# ────────────────────────────────────────────────────────────────────
# 2.  Impute TotalCharges (train-only stats)
# ────────────────────────────────────────────────────────────────────
def impute_total_charges(
    df: pd.DataFrame,
    *,
    fit: bool = True,
    median_value: float | None = None,
) -> tuple[pd.DataFrame, float]:
    """
    Impute TotalCharges:
      * tenure == 0  → set to 0 (domain rule — new customer, no billing)
      * remaining NaN → fill with *training-set* median

    Parameters
    ----------
    fit : bool
        True for training set (computes median).
        False for test set (must pass ``median_value``).
    median_value : float or None
        Pre-computed median from training set (required when fit=False).

    Returns
    -------
    (df, median_value)
    """
    df = df.copy()
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0.0

    if fit:
        median_value = df["TotalCharges"].median()
        logger.info("TotalCharges training median: %.2f", median_value)
    else:
        if median_value is None:
            raise ValueError("median_value is required when fit=False")

    df["TotalCharges"] = df["TotalCharges"].fillna(median_value)
    return df, median_value


# ────────────────────────────────────────────────────────────────────
# 3.  Derived features
# ────────────────────────────────────────────────────────────────────
def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven features."""
    df = df.copy()

    # charges_per_month
    df["charges_per_month"] = df["TotalCharges"] / df["tenure"].clip(lower=1)

    # num_services — count of "Yes" across service columns + MultipleLines
    df["num_services"] = (
        df[SERVICE_COLS]
        .apply(lambda col: (col == "Yes").astype(int))
        .sum(axis=1)
    )
    df["num_services"] += (df["MultipleLines"] == "Yes").astype(int)

    # is_new_customer (tenure ≤ 6 months)
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    return df


# ────────────────────────────────────────────────────────────────────
# 4.  Categorical encoding
# ────────────────────────────────────────────────────────────────────
def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Map binary Yes/No (and Male/Female) to 1/0."""
    df = df.copy()
    for col in BINARY_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})
    return df


def encode_categoricals(
    df: pd.DataFrame,
    *,
    fit_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    One-hot encode categorical columns (drop_first=True).

    When processing test data, pass ``fit_columns`` from training to ensure
    consistent column sets (add missing cols as 0, drop extra).

    Returns
    -------
    (df, column_list)  — column_list to reuse for test set
    """
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)

    if fit_columns is not None:
        # Align test columns to training columns
        for c in fit_columns:
            if c not in df.columns:
                df[c] = 0
        df = df[[c for c in fit_columns if c in df.columns]]
    
    col_list = list(df.columns)
    return df, col_list


# ────────────────────────────────────────────────────────────────────
# 5.  Full transform pipeline
# ────────────────────────────────────────────────────────────────────
def transform(
    df: pd.DataFrame,
    *,
    fit: bool = True,
    median_value: float | None = None,
    fit_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Run the complete feature-engineering pipeline on a single split.

    Parameters
    ----------
    fit : bool
        True for training set.
    median_value : float
        TotalCharges median from training (required when fit=False).
    fit_columns : list[str]
        Column order from training (required when fit=False).

    Returns
    -------
    (transformed_df, artifacts)
        artifacts = {"median_value": ..., "columns": ...}
    """
    # Preserve customerID for later use
    customer_ids = df[ID_COL].copy() if ID_COL in df.columns else None

    df = encode_target(df)

    # Drop customerID from feature matrix
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    df, median_val = impute_total_charges(
        df, fit=fit, median_value=median_value
    )
    df = add_derived_features(df)
    df = encode_binary(df)
    df, cols = encode_categoricals(df, fit_columns=fit_columns)

    # Re-attach customerID as index
    if customer_ids is not None:
        df.index = customer_ids.values
        df.index.name = ID_COL

    artifacts = {"median_value": median_val, "columns": cols}
    return df, artifacts
