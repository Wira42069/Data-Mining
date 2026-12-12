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
BASELINE_FOLDS_PATH = TABLES_DIR / "baseline_folds.csv"       # stage 02 -> 04 (paired comparison)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42     # one seed for the split, the folds, the samplers and the models
TEST_SIZE = 0.20      # stratified 80/20 split (proposal section 4.2)
N_FOLDS = 5           # stratified five-fold cross-validation
N_ITER_SEARCH = 20    # default random-search candidates (stage 07 robustness reference)
# Candidates per model variant in stage 03, larger for models with more settings to tune
# (Logistic Regression has 2, XGBoost 7), so no model is held back by a small search.
N_ITER_BY_MODEL = {
    "Logistic Regression": 20,
    "Decision Tree": 25,
    "KNN": 25,
    "SVM": 25,
    "Random Forest": 30,
    "XGBoost": 40,
}
N_BOOTSTRAP = 1000    # bootstrap resamples for the test-set confidence intervals
# Parallel worker processes for cross-validation. Each worker needs ~300 MB of RAM;
# raise it on a machine with more free memory (e.g. set CHURN_N_JOBS=8), or use 1.
N_JOBS = int(os.environ.get("CHURN_N_JOBS", "2"))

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

# ---- All 19 customer attributes kept after removing leakage, ID and location columns.
# Exploration (stage 01), the demo's value estimate and the subgroup check (stages 04 and
# 06) use all of them.
ALL_NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]
ALL_CATEGORICAL_FEATURES = [
    # Demographics
    "Gender", "Senior Citizen", "Partner", "Dependents",
    # Services
    "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
    "Online Backup", "Device Protection", "Tech Support", "Streaming TV",
    "Streaming Movies",
    # Account and billing
    "Contract", "Paperless Billing", "Payment Method",
]
ALL_FEATURES = ALL_NUMERIC_FEATURES + ALL_CATEGORICAL_FEATURES

# ---- Kept in the data but NOT given to the classifier (version 2, decision log #22).
# Monthly Charges is almost exactly the sum of the prices of the services a customer has
# (R^2 = 0.9988 on the training set), so the services already carry its information and the
# model gave it an implausible large negative weight. Gender and Senior Citizen added no
# predictive value in the training-set ablation (stage 06, version 1) and are kept only to
# CHECK the model per group, not to score customers.
COLLINEAR_EXCLUDED_FEATURES = ["Monthly Charges"]
SENSITIVE_FEATURES = ["Gender", "Senior Citizen"]
EXCLUDED_FEATURES = COLLINEAR_EXCLUDED_FEATURES + SENSITIVE_FEATURES

# ---- The 16 attributes the classifier uses.
NUMERIC_FEATURES = [c for c in ALL_NUMERIC_FEATURES if c not in EXCLUDED_FEATURES]
CATEGORICAL_FEATURES = [c for c in ALL_CATEGORICAL_FEATURES if c not in EXCLUDED_FEATURES]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Attribute groups used to EXPLAIN the model (stage 05 and the demo). Total Charges is
# roughly tenure x monthly charges (r = 0.83 with tenure), so the model cannot separate the
# two effects: their SHAP values partly offset each other. Because SHAP values are
# additive, the sum over a group is an exact attribution, so explanations are reported per
# group.
SERVICE_FEATURES = [
    "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
    "Online Backup", "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies",
]
FEATURE_GROUPS = {
    "Contract": ["Contract"],
    "Tenure & total charges": ["Tenure Months", "Total Charges"],
    "Services": SERVICE_FEATURES,
    "Payment method": ["Payment Method"],
    "Paperless billing": ["Paperless Billing"],
    "Partner & dependents": ["Partner", "Dependents"],
}

# Monthly price of each service, estimated by linear regression of Monthly Charges on the
# services in the training set (R^2 = 0.9988, residual SD about $1). Used by the demo to
# fill in a customer's monthly bill (for the value estimate) when it is not given.
SERVICE_PRICES = {
    ("Phone Service", "Yes"): 20.0,
    ("Multiple Lines", "Yes"): 5.0,
    ("Internet Service", "DSL"): 25.0,
    ("Internet Service", "Fiber optic"): 50.0,
    ("Online Security", "Yes"): 5.0,
    ("Online Backup", "Yes"): 5.0,
    ("Device Protection", "Yes"): 5.0,
    ("Tech Support", "Yes"): 5.0,
    ("Streaming TV", "Yes"): 10.0,
    ("Streaming Movies", "Yes"): 10.0,
}

# ---------------------------------------------------------------------------
# Evaluation settings (proposal section 5)
# ---------------------------------------------------------------------------
# Working assumption for the retention team: at least 7 of every 10 flagged
# customers should be real churners. Stage 02 checks this value on the
# Logistic Regression baseline and then freezes it in FROZEN_CRITERIA_PATH.
PRECISION_FLOOR = 0.70

# Smallest gain over the best simpler variant (in recall points, i.e. 2 percentage points)
# that we accept as worth the extra complexity. Stage 02 freezes it. Version 1 raised it to
# the benchmark's fold-to-fold standard deviation (0.094); that measures how hard the folds
# are, not how uncertain a difference between two models on the SAME folds is, so it made
# almost any model a "tie" (decision log #23).
MIN_IMPROVEMENT_MARGIN = 0.02

# Order used to break near-ties: when several variants score within the margin
# of the top score, we prefer the one that is easiest to explain.
INTERPRETABILITY_ORDER = [
    "Logistic Regression", "Decision Tree", "Random Forest",
    "XGBoost", "KNN", "SVM",
]
