"""The main metric (recall at a 70% precision floor) and its threshold, including edge cases."""
import math

import numpy as np
import pytest

from src.metrics import recall_at_precision_floor, threshold_at_precision_floor

# Six customers ranked from most to least risky; 3 of them churned.
Y = np.array([1, 1, 0, 1, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


def test_recall_at_floor_hand_computed():
    # Flag top 2: precision 2/2, recall 2/3. Top 4: precision 3/4 = 75%, recall 3/3.
    assert recall_at_precision_floor(Y, S, floor=0.70) == pytest.approx(1.0)
    assert recall_at_precision_floor(Y, S, floor=0.80) == pytest.approx(2 / 3)


def test_threshold_is_lowest_score_that_keeps_the_floor():
    assert threshold_at_precision_floor(Y, S, floor=0.70) == pytest.approx(0.6)
    assert threshold_at_precision_floor(Y, S, floor=0.80) == pytest.approx(0.8)


def test_threshold_and_recall_agree():
    t = threshold_at_precision_floor(Y, S, floor=0.70)
    flagged = S >= t
    assert Y[flagged].mean() >= 0.70
    assert Y[flagged].sum() / Y.sum() == recall_at_precision_floor(Y, S, floor=0.70)


def test_perfect_ranking_reaches_full_recall():
    y = np.array([0, 0, 1, 1])
    assert recall_at_precision_floor(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_unreachable_floor_means_flag_nobody():
    y = np.array([0, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.1])       # the only churner is ranked last: max precision 25%
    assert recall_at_precision_floor(y, s, floor=0.70) == 0.0
    assert math.isinf(threshold_at_precision_floor(y, s, floor=0.70))
