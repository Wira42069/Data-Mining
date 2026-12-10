"""
Central configuration for the churn project.

Every script imports its paths, column lists and experiment settings from here,
so a change made in this file applies to the whole pipeline. Nothing in this
file reads data or trains anything.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco_customer_churn.xlsx"
# Public source of the raw file (we link to it instead of re-hosting it).
DATASET_URL = "https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset"
DATASET_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/yeanzc/telco-customer-churn-ibm-dataset"
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Files written by one stage and read by a later one.
SPLIT_INDEX_PATH = MODELS_DIR / "train_test_split.json"      # stage 02 -> 03, 04, 05
FROZEN_CRITERIA_PATH = REPORTS_DIR / "frozen_criteria.json"  # stage 02 -> 03, 04
CV_RESULTS_PATH = TABLES_DIR / "cv_model_comparison.csv"     # stage 03 -> 04
BEST_PARAMS_PATH = MODELS_DIR / "best_params.json"           # stage 03 -> 04
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"         # stage 04 -> 05, app
SHAP_BACKGROUND_PATH = MODELS_DIR / "shap_background.npz"    # stage 05 -> app (no raw data needed)
TEST_RESULTS_PATH = REPORTS_DIR / "test_results.json"        # stage 04 -> report

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42     # one seed for the split, the folds, the samplers and the models
TEST_SIZE = 0.20      # stratified 80/20 split (proposal section 4.2)
N_FOLDS = 5           # stratified five-fold cross-validation
N_ITER_SEARCH = 20    # random-search candidates per model variant
N_BOOTSTRAP = 1000    # bootstrap resamples for the test-set confidence intervals
# Parallel worker processes for cross-validation. Each worker needs ~300 MB of RAM;
# raise it on a machine with more free memory (e.g. set CHURN_N_JOBS=8), or use 1.
N_JOBS = int(os.environ.get("CHURN_N_JOBS", "3"))

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
TARGET_LABEL = "Churn Label"   # "Yes" / "No" as published by IBM
TARGET = "Churn"               # 1 = churned, 0 = stayed (created in data.py)

# Removed because they leak the answer (proposal section 3, "Leakage removal").
LEAKAGE_COLUMNS = ["Churn Value", "Churn Score", "CLTV", "Churn Reason"]

# Removed because they identify a row or a place and carry no behaviour.
ID_LOCATION_COLUMNS = [
    "CustomerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
]

NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]

CATEGORICAL_FEATURES = [
    # Demographics
    "Gender", "Senior Citizen", "Partner", "Dependents",
    # Services
    "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
    "Online Backup", "Device Protection", "Tech Support", "Streaming TV",
    "Streaming Movies",
    # Account and billing
    "Contract", "Paperless Billing", "Payment Method",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Demographic attributes checked for performance differences (fairness check).
SENSITIVE_FEATURES = ["Gender", "Senior Citizen"]

# Attribute groups used to EXPLAIN the model (stage 05 and the demo); the model itself
# still uses all 19 attributes. Monthly Charges is almost exactly the sum of the prices
# of the services a customer has (R^2 about 0.999) and Total Charges is roughly tenure x
# monthly charges, so the model cannot separate their individual effects: their SHAP
# values offset each other. Because SHAP values are additive, the sum over a group is an
# exact attribution for the group, so explanations are reported per group.
FEATURE_GROUPS = {
    "Contract": ["Contract"],
    "Tenure & total charges": ["Tenure Months", "Total Charges"],
    "Services & monthly charges": [
        "Monthly Charges", "Phone Service", "Multiple Lines", "Internet Service",
        "Online Security", "Online Backup", "Device Protection", "Tech Support",
        "Streaming TV", "Streaming Movies",
    ],
    "Payment method": ["Payment Method"],
    "Paperless billing": ["Paperless Billing"],
    "Partner & dependents": ["Partner", "Dependents"],
    "Senior citizen": ["Senior Citizen"],
    "Gender": ["Gender"],
}
SERVICE_FEATURES = FEATURE_GROUPS["Services & monthly charges"][1:]

# ---------------------------------------------------------------------------
# Evaluation settings (proposal section 5)
# ---------------------------------------------------------------------------
# Working assumption for the retention team: at least 7 of every 10 flagged
# customers should be real churners. Stage 02 checks this value on the
# Logistic Regression baseline and then freezes it in FROZEN_CRITERIA_PATH.
PRECISION_FLOOR = 0.70

# Smallest gain over the Logistic Regression baseline (in recall points) that
# we accept as a real improvement. Stage 02 raises it to the baseline's
# fold-to-fold standard deviation if that is larger, then freezes it.
MIN_IMPROVEMENT_MARGIN = 0.02

# Order used to break near-ties: when several variants score within the margin
# of the top score, we prefer the one that is easiest to explain.
INTERPRETABILITY_ORDER = [
    "Logistic Regression", "Decision Tree", "Random Forest",
    "XGBoost", "KNN", "SVM",
]
