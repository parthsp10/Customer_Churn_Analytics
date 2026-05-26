"""
Centralised paths and constants — avoids hardcoded relative paths
scattered across notebooks. All paths are resolved relative to the
project root so the code works regardless of the caller's cwd.
"""

from pathlib import Path

# ── project root ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── data ──────────────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "telco_churn.csv"
FEATURES_CSV = DATA_DIR / "churn_features.csv"
HIGH_RISK_CSV = DATA_DIR / "high_risk_customers.csv"

# ── database ──────────────────────────────────────────────────────
DB_DIR = PROJECT_ROOT / "db"
DB_PATH = DB_DIR / "churn.db"

# ── models ────────────────────────────────────────────────────────
MODELS_DIR = PROJECT_ROOT / "models"
LR_MODEL_PATH = MODELS_DIR / "logistic_regression_churn.pkl"
RF_MODEL_PATH = MODELS_DIR / "random_forest_churn.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

# ── figures ───────────────────────────────────────────────────────
FIGURES_DIR = PROJECT_ROOT / "figures"

# ── constants ─────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

TARGET_COL = "Churn"
ID_COL = "customerID"

# Columns treated as binary Yes/No → 1/0  (gender: Male/Female → 1/0)
BINARY_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]

# Columns one-hot encoded (drop_first=True)
CATEGORICAL_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

# Service columns used for the num_services derived feature
SERVICE_COLS = [
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Risk‐segmentation thresholds
HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.30
