"""The main metric (recall at a 70% precision floor), its threshold, calibration and the tests."""
import math

import numpy as np
import pytest

from src.metrics import (bootstrap_ci, calibration_metrics, hanley_mcneil_auc_test, point_metrics,
                         recall_at_precision_floor, threshold_at_precision_floor, two_proportion_z_test)

# Six customers ranked from most to least risky; 3 of them churned.
Y = np.array([1, 1, 0, 1, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


def test_recall_at_floor_hand_computed():
    # Flag top 2: precision 2/2, recall 2/3. Top 4: precision 3/4 = 75%, recall 3/3.
    assert recall_at_precision_floor(Y, S, floor=0.70) == pytest.approx(1.0)
    assert recall_at_precision_floor(Y, S, floor=0.80) == pytest.approx(2 / 3)


def test_threshold_hand_computed():
    assert threshold_at_precision_floor(Y, S, floor=0.70) == pytest.approx(0.6)
    assert threshold_at_precision_floor(Y, S, floor=0.80) == pytest.approx(0.8)


def test_threshold_ties_take_the_highest_threshold():
    # Recall is 100% at both 0.7 (precision 100%) and 0.6 (precision 75%): flag fewer customers.
    y = np.array([1, 1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    assert threshold_at_precision_floor(y, s, floor=0.70) == pytest.approx(0.7)


def test_threshold_and_recall_agree():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y * 0.3 + rng.uniform(0, 1, 300)
    t = threshold_at_precision_floor(y, s, floor=0.70)
    flagged = s >= t
    assert y[flagged].mean() >= 0.70
    assert y[flagged].sum() / y.sum() == pytest.approx(recall_at_precision_floor(y, s, floor=0.70))


def test_perfect_ranking_reaches_full_recall():
    y = np.array([0, 0, 1, 1])
    assert recall_at_precision_floor(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_unreachable_floor_means_flag_nobody():
    y = np.array([0, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.1])       # the only churner is ranked last: max precision 25%
    assert recall_at_precision_floor(y, s, floor=0.70) == 0.0
    assert math.isinf(threshold_at_precision_floor(y, s, floor=0.70))


def test_point_metrics_single_class_gives_nan_not_an_error():
    m = point_metrics(np.zeros(5, dtype=int), np.linspace(0, 1, 5), 0.5, 0.7)
    assert math.isnan(m["roc_auc"]) and m["flagged"] == 3 and m["churners"] == 0


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = y * 0.5 + rng.uniform(0, 1, 400)
    ci = bootstrap_ci(y, s, 0.8, 0.7, n_boot=200)
    point = point_metrics(y, s, 0.8, 0.7)
    for k in ("roc_auc", "pr_auc", "recall_at_threshold"):
        assert ci[k][0] <= point[k] <= ci[k][1]


def test_bootstrap_skips_single_class_draws():
    ci = bootstrap_ci(np.array([1, 0, 0, 0, 0, 0, 0, 0]), np.linspace(1, 0, 8), 0.5, 0.7, n_boot=100)
    assert all(np.isfinite(v).all() for v in ci.values())


def test_calibration_metrics_perfect_and_overconfident():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    good = calibration_metrics(y, p)
    assert good["ece"] < 0.02 and abs(good["slope"] - 1) < 0.1 and abs(good["intercept"]) < 0.1
    logit = np.log(p / (1 - p))
    extreme = 1 / (1 + np.exp(-3 * logit))           # same ranking, too extreme
    bad = calibration_metrics(y, extreme)
    assert bad["slope"] < 0.5 and bad["brier"] > good["brier"]


def test_hanley_mcneil_matches_textbook_standard_error():
    # Hanley & McNeil (1982) example: AUC 0.8 with 50 positives and 50 negatives -> SE about 0.044.
    out = hanley_mcneil_auc_test(0.8, 50, 50, target=0.5)
    assert out["se"] == pytest.approx(0.0442, abs=0.002)
    assert out["p_value"] < 0.001
    assert hanley_mcneil_auc_test(0.8, 50, 50, target=0.8)["p_value"] == pytest.approx(0.5)


def test_two_proportion_z_test():
    same = two_proportion_z_test(30, 100, 30, 100)
    assert same["diff"] == 0 and same["p_value"] == pytest.approx(1.0)
    diff = two_proportion_z_test(60, 100, 30, 100)
    assert diff["p_value"] < 0.001
    assert math.isnan(two_proportion_z_test(0, 0, 5, 10)["p_value"])
