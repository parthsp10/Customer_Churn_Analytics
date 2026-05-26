"""
Model evaluation, visualization, and risk segmentation.

Fixes applied
-------------
* Adds **Precision-Recall curve** (issue #19).
* Adds **calibration curve** (issue #17).
* Adds **Brier score** as metric (issue #17).
* High-risk CSV preserves **customerID** (issue #20).
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    FIGURES_DIR,
    HIGH_RISK_CSV,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    TARGET_COL,
)

logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")


# ────────────────────────────────────────────────────────────────────
# Metrics
# ────────────────────────────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    label: str = "",
) -> dict[str, float]:
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Brier Score": brier_score_loss(y_true, y_prob),
    }
    if label:
        logger.info("── %s ──", label)
    for k, v in metrics.items():
        logger.info("  %s: %.4f", k, v)
    return metrics


def print_classification_report(y_true, y_pred, label: str = ""):
    report = classification_report(y_true, y_pred)
    logger.info("Classification report (%s):\n%s", label, report)
    return report


# ────────────────────────────────────────────────────────────────────
# Comparison table
# ────────────────────────────────────────────────────────────────────
def build_comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Build a metrics comparison DataFrame from a {model_name: metrics} dict."""
    rows = []
    for model_name, metrics in results.items():
        for metric_name, value in metrics.items():
            rows.append({"Metric": metric_name, "Model": model_name, "Value": value})
    df = pd.DataFrame(rows).pivot(index="Metric", columns="Model", values="Value")
    return df


# ────────────────────────────────────────────────────────────────────
# Plots
# ────────────────────────────────────────────────────────────────────
def plot_confusion_matrices(
    y_true,
    predictions: dict[str, np.ndarray],
) -> None:
    """Side-by-side confusion matrices for each model."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            cbar=False,
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
        )
        ax.set_title(f"{name} — Confusion Matrix", fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Confusion matrix plot saved.")


def plot_roc_curves(
    y_true,
    probabilities: dict[str, np.ndarray],
) -> None:
    """Overlay ROC curves for all models."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, y_prob in probabilities.items():
        RocCurveDisplay.from_predictions(y_true, y_prob, name=name, ax=ax)
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("ROC curve plot saved.")


def plot_precision_recall_curves(
    y_true,
    probabilities: dict[str, np.ndarray],
) -> None:
    """Precision-Recall curves — more informative for imbalanced data (issue #19)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, y_prob in probabilities.items():
        PrecisionRecallDisplay.from_predictions(y_true, y_prob, name=name, ax=ax)
    ax.set_title("Precision-Recall Curve Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Precision-Recall curve plot saved.")


def plot_calibration_curves(
    y_true,
    probabilities: dict[str, np.ndarray],
) -> None:
    """Calibration (reliability) curves (issue #17)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, y_prob in probabilities.items():
        fraction_pos, mean_predicted = calibration_curve(
            y_true, y_prob, n_bins=10, strategy="uniform"
        )
        ax.plot(mean_predicted, fraction_pos, marker="o", label=name)

    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curves", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Calibration curve plot saved.")


def plot_feature_importance(importances: pd.Series, top_n: int = 15) -> None:
    """Bar chart of top feature importances."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top = importances.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    top.plot(kind="barh", ax=ax)
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Feature importance plot saved.")


def plot_churn_probability_dist(y_prob: np.ndarray, label: str = "Model") -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_prob, bins=30, edgecolor="black", alpha=0.7)
    ax.set_title(f"Churn Probability Distribution — {label}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Churn Probability")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_probability_dist.png", dpi=150, bbox_inches="tight")
    plt.close()


# ────────────────────────────────────────────────────────────────────
# Risk segmentation + export
# ────────────────────────────────────────────────────────────────────
def assign_risk(prob: float) -> str:
    if prob >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    elif prob >= MEDIUM_RISK_THRESHOLD:
        return "Medium Risk"
    else:
        return "Low Risk"


def build_risk_report(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """
    Build a risk-scored DataFrame.  customerID is the index of X_test
    so it flows into the output automatically (issue #20).
    """
    results = X_test.copy()
    results["actual_churn"] = y_test
    results["churn_probability"] = y_prob
    results["risk_segment"] = results["churn_probability"].apply(assign_risk)
    return results


def export_high_risk(results: pd.DataFrame) -> pd.DataFrame:
    high = results[results["risk_segment"] == "High Risk"].sort_values(
        "churn_probability", ascending=False
    )
    high.to_csv(HIGH_RISK_CSV)   # index=customerID is written automatically
    logger.info(
        "Exported %d high-risk customers → %s (with customerID)",
        len(high),
        HIGH_RISK_CSV,
    )
    return high
