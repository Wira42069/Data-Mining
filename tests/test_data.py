"""Data cleaning, leakage guard and the frozen train/test split."""
import json

import pandas as pd

from src import config
from src.data import clean, load_split


def test_feature_lists_are_consistent():
    assert len(config.FEATURES) == 19
    assert set(config.NUMERIC_FEATURES).isdisjoint(config.CATEGORICAL_FEATURES)
    grouped = [c for cols in config.FEATURE_GROUPS.values() for c in cols]
    assert sorted(grouped) == sorted(config.FEATURES), "every feature belongs to exactly one SHAP group"


def test_no_leakage_or_id_columns_are_predictors():
    forbidden = set(config.LEAKAGE_COLUMNS) | set(config.ID_LOCATION_COLUMNS) | {config.TARGET_LABEL, config.TARGET}
    assert forbidden.isdisjoint(config.FEATURES)


def test_clean_fills_blank_total_for_new_customers_and_strips_text():
    df = pd.DataFrame({
        "Tenure Months": [0, 5],
        "Total Charges": [" ", 120.5],
        "Contract": [" Month-to-month ", "Two year"],
        config.TARGET_LABEL: ["No", "Yes"],
    })
    out = clean(df)
    assert out["Total Charges"].tolist() == [0.0, 120.5]
    assert out["Contract"].tolist() == ["Month-to-month", "Two year"]
    assert out[config.TARGET].tolist() == [0, 1]


def test_raw_file_cleans_without_missing_values(raw_data):
    df = clean(raw_data)
    assert len(df) == 7043
    assert df[config.FEATURES].isna().sum().sum() == 0
    assert 0.26 < df[config.TARGET].mean() < 0.27


def test_saved_split_is_disjoint_stratified_80_20(raw_data):
    idx = json.loads(config.SPLIT_INDEX_PATH.read_text())
    train, test = set(idx["train_index"]), set(idx["test_index"])
    assert train.isdisjoint(test) and len(train) + len(test) == 7043
    assert abs(len(test) / 7043 - config.TEST_SIZE) < 0.001
    _, _, y_train, y_test = load_split()
    assert abs(y_train.mean() - y_test.mean()) < 0.005
