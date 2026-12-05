"""
KDD stages 1 and 2: Selection and Preprocessing (cleaning).

load_raw()    reads the IBM Telco file exactly as downloaded.
clean()       applies row-level fixes that do not learn anything from the data,
              so it is safe to run before the train/test split.
select()      keeps the predictors and the target and drops leakage, ID and
              location columns.
load_dataset() chains the three and is what the other modules call.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config


def cv_splitter() -> StratifiedKFold:
    """The one set of five stratified folds shared by every model (fair comparison)."""
    return StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def load_raw(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw Excel file (7,043 rows x 33 columns)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            f"Download Telco_customer_churn.xlsx from {config.DATASET_URL}\n"
            f"and place it in {path.parent}, or run: python scripts/00_download_data.py"
        )
    return pd.read_excel(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix data-quality issues found in the exploration stage.

    * Total Charges is stored as text and is blank (" ") for 11 customers whose
      tenure is 0 months. They have not been billed yet, so their true total is
      0. This is a fixed rule per row, not a statistic learned from the data,
      so applying it before the split cannot leak test information.
    * The target "Churn Label" (Yes/No) becomes a 0/1 column "Churn".
    * Leading/trailing spaces are stripped from text columns.
    """
    df = df.copy()

    # Strip only real strings: Total Charges mixes numbers and blank strings,
    # and .str.strip() would turn its numbers into NaN.
    text_cols = df.select_dtypes(include="object").columns
    df[text_cols] = df[text_cols].apply(lambda s: s.map(lambda v: v.strip() if isinstance(v, str) else v))

    total = pd.to_numeric(df["Total Charges"], errors="coerce")
    blank_total = total.isna()
    # Every blank total belongs to a brand-new customer (tenure 0).
    assert (df.loc[blank_total, "Tenure Months"] == 0).all(), "Unexpected blank Total Charges"
    df["Total Charges"] = total.fillna(0.0)

    df[config.TARGET] = (df[config.TARGET_LABEL] == "Yes").astype(int)
    return df


def select(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the 19 predictors and the target; drop leakage, ID and location columns."""
    return df[config.FEATURES + [config.TARGET]].copy()


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Return X (19 predictor columns) and y (0/1 churn flag) for all 7,043 customers."""
    df = select(clean(load_raw()))
    return df[config.FEATURES], df[config.TARGET]


def make_split(X: pd.DataFrame, y: pd.Series):
    """
    Stratified 80/20 train/test split with a fixed seed.

    Both parts keep the 26.5% churn rate. The row indices are saved to disk so
    every later stage (and every team member) uses exactly the same split.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SPLIT_INDEX_PATH, "w") as f:
        json.dump(
            {"train_index": X_train.index.tolist(), "test_index": X_test.index.tolist()},
            f,
        )
    return X_train, X_test, y_train, y_test


def load_split():
    """Reload the saved split so every stage uses identical rows."""
    if not config.SPLIT_INDEX_PATH.exists():
        raise FileNotFoundError("Run scripts/02_baseline_and_freeze.py first to create the split.")
    X, y = load_dataset()
    with open(config.SPLIT_INDEX_PATH) as f:
        idx = json.load(f)
    tr, te = np.array(idx["train_index"]), np.array(idx["test_index"])
    return X.loc[tr], X.loc[te], y.loc[tr], y.loc[te]
