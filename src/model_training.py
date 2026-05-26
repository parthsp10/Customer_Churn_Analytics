"""
Model training, hyperparameter tuning, calibration, and persistence.

Fixes applied
-------------
* Adds **hyperparameter tuning** via RandomizedSearchCV (issue #7).
* Sets ``random_state`` on LogisticRegression (issue #10).
* Adds **XGBoost** as a third model candidate (issue #18).
* Adds **CalibratedClassifierCV** for probability calibration (issue #17).
* Persists models & scaler with ``joblib.dump()`` (issue #3).
* Caps Random Forest ``max_depth`` to prevent overfitting (issue #7).
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
from scipy.stats import randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.config import (
    CV_FOLDS,
    LR_MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RF_MODEL_PATH,
    SCALER_PATH,
)

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────
# Scaling
# ────────────────────────────────────────────────────────────────────
def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


# ────────────────────────────────────────────────────────────────────
# Logistic Regression
# ────────────────────────────────────────────────────────────────────
def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> LogisticRegression:
    """Logistic Regression baseline with fixed random_state."""
    model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,   # ← issue #10 fix
    )
    model.fit(X_train, y_train)
    logger.info("Logistic Regression trained.")
    return model


# ────────────────────────────────────────────────────────────────────
# Random Forest with hyperparameter tuning
# ────────────────────────────────────────────────────────────────────
RF_PARAM_DIST: dict[str, Any] = {
    "n_estimators": randint(100, 500),
    "max_depth": randint(5, 25),          # ← capped (issue #7)
    "min_samples_split": randint(5, 30),
    "min_samples_leaf": randint(1, 15),
    "max_features": ["sqrt", "log2"],
    "class_weight": ["balanced", "balanced_subsample"],
}


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_iter: int = 30,
) -> RandomForestClassifier:
    """
    Random Forest with RandomizedSearchCV hyperparameter tuning.
    Uses StratifiedKFold to respect class imbalance (issue #7).
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE),
        param_distributions=RF_PARAM_DIST,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    logger.info(
        "Best RF params: %s  |  CV ROC-AUC: %.4f",
        search.best_params_,
        search.best_score_,
    )
    return search.best_estimator_


# ────────────────────────────────────────────────────────────────────
# XGBoost (issue #18 — additional model)
# ────────────────────────────────────────────────────────────────────
def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
):
    """XGBoost with light RandomizedSearchCV."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        logger.warning("xgboost not installed — skipping XGBoost training.")
        return None

    # Compute scale_pos_weight for class imbalance
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    spw = neg / pos if pos > 0 else 1.0

    param_dist = {
        "n_estimators": randint(100, 400),
        "max_depth": randint(3, 10),
        "learning_rate": uniform(0.01, 0.29),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
        "scale_pos_weight": [spw],
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            use_label_encoder=False,
        ),
        param_distributions=param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    logger.info(
        "Best XGB params: %s  |  CV ROC-AUC: %.4f",
        search.best_params_,
        search.best_score_,
    )
    return search.best_estimator_


# ────────────────────────────────────────────────────────────────────
# Calibration (issue #17)
# ────────────────────────────────────────────────────────────────────
def calibrate_model(model, X_train, y_train):
    """
    Wrap a classifier with CalibratedClassifierCV so predicted
    probabilities are well-calibrated (important for risk scoring).
    """
    cal = CalibratedClassifierCV(model, cv=CV_FOLDS, method="isotonic")
    cal.fit(X_train, y_train)
    logger.info("Model calibrated with isotonic regression.")
    return cal


# ────────────────────────────────────────────────────────────────────
# Persistence (issue #3)
# ────────────────────────────────────────────────────────────────────
def save_artifacts(
    *,
    scaler: StandardScaler,
    lr_model,
    rf_model,
    xgb_model=None,
) -> None:
    """Persist models and scaler to disk via joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, SCALER_PATH)
    logger.info("Scaler saved → %s", SCALER_PATH)

    joblib.dump(lr_model, LR_MODEL_PATH)
    logger.info("Logistic Regression saved → %s", LR_MODEL_PATH)

    joblib.dump(rf_model, RF_MODEL_PATH)
    logger.info("Random Forest saved → %s", RF_MODEL_PATH)

    if xgb_model is not None:
        xgb_path = MODELS_DIR / "xgboost_churn.pkl"
        joblib.dump(xgb_model, xgb_path)
        logger.info("XGBoost saved → %s", xgb_path)
