"""
Evaluation metrics (proposal section 5).

Main metric
-----------
recall_at_precision_floor: rank customers by churn score, flag from the top down
while precision stays at or above the floor (70%), and report the share of all
real churners caught. Higher is better. It answers the retention team's
question: "If at most 3 in 10 of the people we call would have stayed anyway,
how many of the leavers do we reach?"

Supporting metrics
------------------
PR-AUC (average precision), ROC-AUC, precision / recall / F1 at the model's
default decision rule, and calibration (Brier score, log loss, expected
calibration error, calibration slope and intercept).

Statistical tests
-----------------
Hanley-McNeil z-test for "ROC-AUC above a target" and a two-proportion z-test for
comparing rates between two customer groups (fairness checks).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config

# Score sources tried in order: probability first, then SVM-style margin.
RESPONSE_METHODS = ("predict_proba", "decision_function")


# ---------------------------------------------------------------------------
# Main metric and its operating threshold
# ---------------------------------------------------------------------------
def _floor_points(y_true, y_score, floor):
    """Precision, recall and thresholds of the PR curve, restricted to points that
    have a threshold (the final precision=1, recall=0 point has none)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]
    ok = np.where(precision >= floor)[0]
    return precision, recall, thresholds, ok


def recall_at_precision_floor(y_true, y_score, floor: float = config.PRECISION_FLOOR) -> float:
    """Highest recall reachable at any threshold whose precision is >= floor (0 if none)."""
    _, recall, _, ok = _floor_points(y_true, y_score, floor)
    return float(recall[ok].max()) if len(ok) else 0.0


def threshold_at_precision_floor(y_true, y_score, floor: float = config.PRECISION_FLOOR) -> float:
    """
    Score threshold that reaches the highest recall while precision stays >= floor.

    Several thresholds can give the same (highest) recall: lowering the threshold
    past customers who all stayed adds false alarms but no churners. Among those
    ties we take the HIGHEST threshold, which flags the fewest customers for the
    same recall (and so has the best precision). Returns +inf if the floor is never
    reached (meaning: flag nobody).
    """
    _, recall, thresholds, ok = _floor_points(y_true, y_score, floor)
    if len(ok) == 0:
        return float("inf")
    max_rec = recall[ok].max()
    # thresholds are increasing, so the last tied point is the highest threshold
    best = ok[np.where(recall[ok] == max_rec)[0][-1]]
    return float(thresholds[best])


def get_score(model, X) -> np.ndarray:
    """Continuous churn score from any fitted model (probability or SVM margin)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# ---------------------------------------------------------------------------
# scikit-learn scorers for cross-validation
# ---------------------------------------------------------------------------
def build_scorers(floor: float) -> dict:
    """Scorer dictionary used by every cross-validation run (same metrics for every model)."""
    return {
        "recall_at_floor": make_scorer(
            recall_at_precision_floor, response_method=RESPONSE_METHODS, floor=floor
        ),
        "pr_auc": make_scorer(average_precision_score, response_method=RESPONSE_METHODS),
        "roc_auc": make_scorer(roc_auc_score, response_method=RESPONSE_METHODS),
        # Threshold metrics at the model's default rule (0.5 probability / 0 margin).
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }


METRIC_NAMES = ["recall_at_floor", "pr_auc", "roc_auc", "precision", "recall", "f1"]


# ---------------------------------------------------------------------------
# Test-set evaluation with bootstrap confidence intervals
# ---------------------------------------------------------------------------
def point_metrics(y_true, y_score, threshold: float, floor: float) -> dict:
    """All test metrics for one set of predictions.

    Ranking metrics (ROC-AUC, PR-AUC, recall at the floor) are undefined when only
    one class is present (e.g. a small subgroup with no churners); they are NaN then.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    return {
        "recall_at_floor": recall_at_precision_floor(y_true, y_score, floor) if both else float("nan"),
        "pr_auc": average_precision_score(y_true, y_score) if both else float("nan"),
        "roc_auc": roc_auc_score(y_true, y_score) if both else float("nan"),
        "precision_at_threshold": precision_score(y_true, y_pred, zero_division=0),
        "recall_at_threshold": recall_score(y_true, y_pred, zero_division=0),
        "f1_at_threshold": f1_score(y_true, y_pred, zero_division=0),
        "flagged": int(y_pred.sum()),
        "true_positives": int(((y_pred == 1) & (y_true == 1)).sum()),
        "churners": int(y_true.sum()),
        "customers": int(len(y_true)),
    }


CI_KEYS = ["recall_at_floor", "pr_auc", "roc_auc",
           "precision_at_threshold", "recall_at_threshold", "f1_at_threshold"]


def bootstrap_ci(y_true, y_score, threshold: float, floor: float,
                 n_boot: int = config.N_BOOTSTRAP, seed: int = config.RANDOM_STATE,
                 keys: list[str] | None = None) -> dict:
    """
    95% percentile bootstrap intervals for the test metrics.

    The test set holds about 1,400 customers (about 370 churners), so a single
    number hides real uncertainty. We resample customers with replacement n_boot
    times and recompute each metric. Resampling is NOT stratified: the churn rate
    of a new batch of customers also varies, and that variation belongs in the
    interval. Draws that happen to contain only one class are skipped (they leave
    the ranking metrics undefined).
    """
    keys = CI_KEYS if keys is None else keys
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = point_metrics(y_true[idx], y_score[idx], threshold, floor)
        for k in keys:
            samples[k].append(m[k])
    out = {}
    for k, v in samples.items():
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        out[k] = ((float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                  if len(v) else (float("nan"), float("nan")))
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def calibration_metrics(y_true, prob, n_bins: int = 10) -> dict:
    """
    How well the predicted probabilities match what happened.

    brier        mean squared error of the probabilities (lower is better)
    log_loss     cross-entropy (lower is better)
    ece          expected calibration error: average gap between predicted and
                 observed churn rate over 10 equal-count bins
    slope        calibration slope: 1 is ideal; below 1 means the scores are too
                 extreme, above 1 too timid
    intercept    calibration-in-the-large: 0 is ideal
    """
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    ece = sum(len(b) / len(p) * abs(p[b].mean() - y_true[b].mean()) for b in bins if len(b))
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y_true)
    return {
        "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p)),
        "ece": float(ece),
        "slope": float(lr.coef_[0, 0]),
        "intercept": float(lr.intercept_[0]),
    }


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def hanley_mcneil_auc_test(auc: float, n_pos: int, n_neg: int, target: float) -> dict:
    """
    One-sided z-test of H0: true ROC-AUC <= target (Hanley & McNeil, 1982).

    The standard error depends only on the AUC and the class counts. Returns the
    standard error, the z statistic and the one-sided p-value.
    """
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    se = float(np.sqrt(max(var, 1e-12)))
    z = (auc - target) / se
    return {"se": se, "z": float(z), "p_value": float(1 - norm.cdf(z))}


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    """
    Two-sided z-test of H0: the two groups have the same rate (k1/n1 vs k2/n2).

    Used for subgroup checks (e.g. recall for men vs women). Returns the difference,
    z and p-value; NaN when a group is empty or the pooled rate is 0 or 1.
    """
    if n1 == 0 or n2 == 0:
        return {"diff": float("nan"), "z": float("nan"), "p_value": float("nan")}
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"diff": float(p1 - p2), "z": float("nan"), "p_value": float("nan")}
    z = (p1 - p2) / se
    return {"diff": float(p1 - p2), "z": float(z), "p_value": float(2 * (1 - norm.cdf(abs(z))))}
