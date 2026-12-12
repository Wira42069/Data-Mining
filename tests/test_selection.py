"""The frozen model-selection rule (src/selection.py) on hand-made score tables."""
import pandas as pd
import pytest

from src.selection import select_variant


def _table(rows):
    return pd.DataFrame(rows, columns=["variant", "model", "recall_at_floor_mean", "roc_auc_mean", "pr_auc_mean"])


TARGETS = dict(roc_auc_target=0.85, pr_auc_target=0.66, margin=0.02)


def test_most_interpretable_within_the_margin_wins():
    t = _table([("XGB", "XGBoost", 0.560, 0.86, 0.68), ("LR", "Logistic Regression", 0.545, 0.86, 0.67)])
    chosen, ranked = select_variant(t, **TARGETS)
    assert chosen["variant"] == "LR" and chosen["auc_targets_met"]
    assert ranked.set_index("variant").loc["XGB", "is_top"]


def test_outside_the_margin_the_top_score_wins():
    t = _table([("XGB", "XGBoost", 0.600, 0.86, 0.68), ("LR", "Logistic Regression", 0.545, 0.86, 0.67)])
    assert select_variant(t, **TARGETS)[0]["variant"] == "XGB"


def test_variants_missing_the_auc_targets_are_not_eligible():
    t = _table([("KNN", "KNN", 0.650, 0.80, 0.60),                 # best recall, misses both targets
                ("RF", "Random Forest", 0.560, 0.86, 0.67),
                ("LR", "Logistic Regression", 0.500, 0.86, 0.67)])
    chosen, ranked = select_variant(t, **TARGETS)
    assert chosen["variant"] == "RF"
    assert not ranked.set_index("variant").loc["KNN", "meets_auc_targets"]
    assert not ranked.set_index("variant").loc["KNN", "within_margin_of_top"]


def test_targets_are_compared_at_three_decimals():
    t = _table([("LR", "Logistic Regression", 0.5, 0.8496, 0.6604)])
    assert select_variant(t, **TARGETS)[0]["auc_targets_met"]


def test_fallback_when_no_variant_meets_the_targets():
    t = _table([("SVM", "SVM", 0.55, 0.80, 0.60), ("DT", "Decision Tree", 0.54, 0.79, 0.59)])
    chosen, _ = select_variant(t, **TARGETS)
    assert chosen["variant"] == "DT" and not chosen["auc_targets_met"]


def test_empty_table_is_an_error():
    with pytest.raises(ValueError):
        select_variant(_table([]), **TARGETS)
