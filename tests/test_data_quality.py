import pytest
import pandas as pd
import numpy as np

from src.data_loader import EXPECTED_COLUMNS
from src.config import RAW_CSV, TARGET_COL

@pytest.fixture
def raw_data():
    if not RAW_CSV.exists():
        pytest.skip(f"Raw data file not found: {RAW_CSV}")
    return pd.read_csv(RAW_CSV)

def test_data_schema(raw_data):
    """Test that the raw data has the expected schema."""
    missing = set(EXPECTED_COLUMNS) - set(raw_data.columns)
    assert not missing, f"Missing columns in raw data: {missing}"

def test_target_column(raw_data):
    """Test that the target column has expected values."""
    assert TARGET_COL in raw_data.columns
    unique_values = set(raw_data[TARGET_COL].unique())
    assert unique_values.issubset({"Yes", "No"}), f"Unexpected values in target column: {unique_values}"

def test_no_complete_duplicates(raw_data):
    """Test that there are no completely duplicated rows."""
    assert not raw_data.duplicated().any(), "Found completely duplicated rows"

def test_customer_id_unique(raw_data):
    """Test that customer IDs are unique."""
    assert raw_data["customerID"].is_unique, "Found duplicate customerIDs"
