"""
End-to-end churn prediction pipeline.

Usage
-----
    python -m src.pipeline          # from project root
    python src/pipeline.py          # alternative

This script replaces the manual "run notebooks 01-04 in order" workflow
with a single reproducible entry point (issue #22).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure project root is on sys.path when running as a script
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import (
    CV_FOLDS,
    DATA_DIR,
    FEATURES_CSV,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_loader import load_and_ingest
from src.evaluation import (
    build_comparison_table,
    build_risk_report,
    compute_metrics,
    export_high_risk,
    plot_calibration_curves,
    plot_churn_probability_dist,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_precision_recall_curves,
    plot_roc_curves,
    print_classification_report,
)
from src.feature_engineering import transform
from src.model_training import (
    calibrate_model,
    fit_scaler,
    save_artifacts,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def run() -> None:
    # ── 1.  Data ingestion ───────────────────────────────────────
    logger.info("═══ STEP 1: Data Ingestion ═══")
    df = load_and_ingest()
    logger.info("Raw data shape: %s", df.shape)

    # ── 2.  Train / Test split (BEFORE feature engineering) ──────
    logger.info("═══ STEP 2: Train/Test Split ═══")
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["Churn"].map({"Yes": 1, "No": 0}),
    )
    logger.info("Train: %d  |  Test: %d", len(train_df), len(test_df))

    # ── 3.  Feature engineering (leak-free) ──────────────────────
    logger.info("═══ STEP 3: Feature Engineering ═══")
    train_fe, artifacts = transform(train_df, fit=True)
    test_fe, _ = transform(
        test_df,
        fit=False,
        median_value=artifacts["median_value"],
        fit_columns=artifacts["columns"],
    )

    # Align columns between train and test
    common_cols = [c for c in train_fe.columns if c in test_fe.columns]
    train_fe = train_fe[common_cols]
    test_fe = test_fe[common_cols]

    X_train = train_fe.drop(columns=[TARGET_COL])
    y_train = train_fe[TARGET_COL].values
    X_test = test_fe.drop(columns=[TARGET_COL])
    y_test = test_fe[TARGET_COL].values

    logger.info("Feature matrix: %d features", X_train.shape[1])

    # Save full feature set for reference
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([train_fe, test_fe]).to_csv(FEATURES_CSV)
    logger.info("Feature CSV saved → %s", FEATURES_CSV)

    # ── 4.  Scaling ──────────────────────────────────────────────
    logger.info("═══ STEP 4: Scaling ═══")
    scaler = fit_scaler(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── 5.  Model training ───────────────────────────────────────
    logger.info("═══ STEP 5: Model Training ═══")

    # Logistic Regression (on scaled data)
    lr_model = train_logistic_regression(X_train_scaled, y_train)

    # Random Forest with hyperparameter tuning (on unscaled data)
    rf_model = train_random_forest(X_train.values, y_train, n_iter=30)

    # XGBoost (on unscaled data)
    xgb_model = train_xgboost(X_train.values, y_train)

    # ── 6.  Calibration ──────────────────────────────────────────
    logger.info("═══ STEP 6: Calibration ═══")
    rf_calibrated = calibrate_model(rf_model, X_train.values, y_train)

    # ── 7.  Evaluation ───────────────────────────────────────────
    logger.info("═══ STEP 7: Evaluation ═══")

    models = {
        "Logistic Regression": {
            "pred": lr_model.predict(X_test_scaled),
            "prob": lr_model.predict_proba(X_test_scaled)[:, 1],
        },
        "Random Forest": {
            "pred": rf_model.predict(X_test.values),
            "prob": rf_model.predict_proba(X_test.values)[:, 1],
        },
        "RF (Calibrated)": {
            "pred": rf_calibrated.predict(X_test.values),
            "prob": rf_calibrated.predict_proba(X_test.values)[:, 1],
        },
    }

    if xgb_model is not None:
        models["XGBoost"] = {
            "pred": xgb_model.predict(X_test.values),
            "prob": xgb_model.predict_proba(X_test.values)[:, 1],
        }

    all_metrics = {}
    for name, preds in models.items():
        m = compute_metrics(y_test, preds["pred"], preds["prob"], label=name)
        all_metrics[name] = m
        print_classification_report(y_test, preds["pred"], label=name)

    comparison = build_comparison_table(all_metrics)
    logger.info("Model Comparison:\n%s", comparison.to_string())

    # ── 8.  Plots ────────────────────────────────────────────────
    logger.info("═══ STEP 8: Plots ═══")
    predictions = {n: m["pred"] for n, m in models.items()}
    probabilities = {n: m["prob"] for n, m in models.items()}

    plot_confusion_matrices(y_test, predictions)
    plot_roc_curves(y_test, probabilities)
    plot_precision_recall_curves(y_test, probabilities)
    plot_calibration_curves(y_test, probabilities)

    # Feature importance (from best RF)
    fi = pd.Series(
        rf_model.feature_importances_, index=X_train.columns
    ).sort_values(ascending=False)
    plot_feature_importance(fi)

    # Probability distribution (calibrated RF)
    plot_churn_probability_dist(
        models["RF (Calibrated)"]["prob"], label="RF (Calibrated)"
    )

    # ── 9.  Risk segmentation ────────────────────────────────────
    logger.info("═══ STEP 9: Risk Segmentation ═══")
    # Use calibrated RF for business outputs
    best_prob = models["RF (Calibrated)"]["prob"]
    risk_df = build_risk_report(X_test, y_test, best_prob)
    logger.info(
        "Risk distribution:\n%s",
        risk_df.groupby("risk_segment")["actual_churn"]
        .agg(total_customers="count", churn_rate="mean")
        .sort_values("churn_rate", ascending=False)
        .to_string(),
    )
    export_high_risk(risk_df)

    # ── 10. Persist models ───────────────────────────────────────
    logger.info("═══ STEP 10: Model Persistence ═══")
    save_artifacts(
        scaler=scaler,
        lr_model=lr_model,
        rf_model=rf_calibrated,
        xgb_model=xgb_model,
    )

    logger.info("═══ PIPELINE COMPLETE ═══")


if __name__ == "__main__":
    run()
