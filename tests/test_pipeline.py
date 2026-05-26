import pytest
import pandas as pd
import numpy as np
from src.data_loader import clean_columns, fix_total_charges
from src.feature_engineering import encode_target, impute_total_charges, add_derived_features, encode_binary, encode_categoricals, transform

def test_clean_columns():
    df = pd.DataFrame({"  col 1  ": [1], "col_2": [2]})
    cleaned = clean_columns(df)
    assert list(cleaned.columns) == ["col_1", "col_2"]

def test_fix_total_charges():
    df = pd.DataFrame({"TotalCharges": ["100.5", " ", "200"]})
    fixed = fix_total_charges(df)
    assert fixed["TotalCharges"].isna().sum() == 1
    assert fixed["TotalCharges"][0] == 100.5

def test_transform_pipeline_no_leakage():
    # Create mock train and test sets
    train_df = pd.DataFrame({
        "customerID": ["1", "2", "3"],
        "tenure": [10, 0, 20],
        "TotalCharges": [100.0, np.nan, 300.0],
        "gender": ["Male", "Female", "Male"],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "No"],
        "PhoneService": ["Yes", "Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["Yes", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "No", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
        "MonthlyCharges": [10.0, 50.0, 20.0],
        "Churn": ["No", "Yes", "No"]
    })
    
    test_df = pd.DataFrame({
        "customerID": ["4", "5"],
        "tenure": [5, 10],
        "TotalCharges": [np.nan, 150.0], # To check imputation using train median
        "gender": ["Female", "Male"],
        "Partner": ["Yes", "No"],
        "Dependents": ["Yes", "Yes"],
        "PhoneService": ["No", "Yes"],
        "MultipleLines": ["No phone service", "Yes"],
        "InternetService": ["No", "DSL"],
        "OnlineSecurity": ["No internet service", "No"],
        "OnlineBackup": ["No internet service", "Yes"],
        "DeviceProtection": ["No internet service", "No"],
        "TechSupport": ["No internet service", "Yes"],
        "StreamingTV": ["No internet service", "No"],
        "StreamingMovies": ["No internet service", "No"],
        "Contract": ["Two year", "Month-to-month"],
        "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": ["Mailed check", "Credit card (automatic)"], # unseen in train
        "MonthlyCharges": [20.0, 15.0],
        "Churn": ["No", "No"]
    })

    # Train transform
    train_fe, artifacts = transform(train_df, fit=True)
    
    assert "Churn" in train_fe.columns
    assert "customerID" not in train_fe.columns # should be index
    assert train_fe.index.name == "customerID"
    
    median_val = artifacts["median_value"]
    assert median_val == 100.0 # median of [100.0, 0.0, 300.0] is 100.0

    # Test transform
    test_fe, _ = transform(test_df, fit=False, median_value=artifacts["median_value"], fit_columns=artifacts["columns"])

    # Test that test_fe TotalCharges for id '4' is 200.0
    assert test_fe.loc["4", "TotalCharges"] == 100.0

    # Ensure columns match (test gets train columns, extra ones dropped, missing ones added as 0)
    for c in artifacts["columns"]:
        assert c in test_fe.columns
