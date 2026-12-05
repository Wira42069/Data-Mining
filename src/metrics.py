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
PR-AUC (average precision), ROC-AUC, and precision / recall / F1 at the model's
default decision rule.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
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
def recall_at_precision_floor(y_true, y_score, floor: float = config.PRECISION_FLOOR) -> float:
    """Highest recall reachable at any threshold whose precision is >= floor (0 if none)."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ok = precision >= floor
    return float(recall[ok].max()) if ok.any() else 0.0


def threshold_at_precision_floor(y_true, y_score, floor: float = config.PRECISION_FLOOR) -> float:
    """
    Lowest score threshold whose precision is still >= floor.

    The lowest such threshold flags the most customers, so it gives the highest
    recall that respects the floor. Returns +inf if the floor is never reached
    (meaning: flag nobody).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision[i] belongs to thresholds[i]; the final (precision=1, recall=0) point has no threshold.
    precision, recall = precision[:-1], recall[:-1]
    ok = np.where(precision >= floor)[0]
    if len(ok) == 0:
        return float("inf")
    best = ok[np.argmax(recall[ok])]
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
    """All test metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "recall_at_floor": recall_at_precision_floor(y_true, y_score, floor),
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "precision_at_threshold": precision_score(y_true, y_pred, zero_division=0),
        "recall_at_threshold": recall_score(y_true, y_pred, zero_division=0),
        "f1_at_threshold": f1_score(y_true, y_pred, zero_division=0),
        "flagged": int(y_pred.sum()),
        "true_positives": int(((y_pred == 1) & (y_true == 1)).sum()),
        "churners": int(y_true.sum()),
        "customers": int(len(y_true)),
    }


def bootstrap_ci(y_true, y_score, threshold: float, floor: float,
                 n_boot: int = config.N_BOOTSTRAP, seed: int = config.RANDOM_STATE) -> dict:
    """
    95% percentile bootstrap intervals for the test metrics.

    The test set holds about 1,400 customers (about 370 churners), so a single
    number hides real uncertainty. We resample customers with replacement
    n_boot times, keeping the churn rate stratified, and recompute each metric.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    keys = ["recall_at_floor", "pr_auc", "roc_auc",
            "precision_at_threshold", "recall_at_threshold", "f1_at_threshold"]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = point_metrics(y_true[idx], y_score[idx], threshold, floor)
        for k in keys:
            samples[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in samples.items()}
