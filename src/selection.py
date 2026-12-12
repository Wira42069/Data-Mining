"""
The frozen model-selection rule (written down in stage 02, applied in stage 04 and
audited inside nested cross-validation in stage 07).

1. Keep the tuned variants whose CV mean ROC-AUC and PR-AUC reach the frozen targets
   (the plain Logistic Regression benchmark's CV scores, rounded to 3 decimals).
2. Among them, find the best CV mean recall at the precision floor ("top").
3. Of the variants within the margin (0.02) of the top, choose the most interpretable
   model (config.INTERPRETABILITY_ORDER); ties go to the higher recall.
If no variant reaches both targets, steps 2-3 run on all variants and the result says so.
"""
from __future__ import annotations

import pandas as pd

from . import config


def select_variant(table: pd.DataFrame, roc_auc_target: float, pr_auc_target: float,
                   margin: float) -> tuple[pd.Series, pd.DataFrame]:
    """
    Apply the rule to a table with columns variant, model, recall_at_floor_mean,
    roc_auc_mean and pr_auc_mean. Returns the chosen row (with auc_targets_met) and the
    ranked table with the columns meets_auc_targets, within_margin_of_top, is_top, selected.
    """
    if table.empty:
        raise ValueError("No variants to select from")
    ranked = table.sort_values("recall_at_floor_mean", ascending=False).reset_index(drop=True)
    ranked["meets_auc_targets"] = ((ranked["roc_auc_mean"].round(3) >= roc_auc_target)
                                   & (ranked["pr_auc_mean"].round(3) >= pr_auc_target))
    targets_met = bool(ranked["meets_auc_targets"].any())
    pool = ranked[ranked["meets_auc_targets"]] if targets_met else ranked
    top = pool.iloc[0]
    ranked["within_margin_of_top"] = (ranked["variant"].isin(pool["variant"])
                                      & (ranked["recall_at_floor_mean"] >= top["recall_at_floor_mean"] - margin))
    rank = {m: i for i, m in enumerate(config.INTERPRETABILITY_ORDER)}
    ranked["interpretability_rank"] = ranked["model"].map(rank).fillna(len(rank)).astype(int)
    candidates = ranked[ranked["within_margin_of_top"]].sort_values(
        ["interpretability_rank", "recall_at_floor_mean"], ascending=[True, False])
    chosen = candidates.iloc[0].copy()
    ranked["is_top"] = ranked["variant"] == top["variant"]
    ranked["selected"] = ranked["variant"] == chosen["variant"]
    chosen["auc_targets_met"] = targets_met
    return chosen, ranked


def select_from_frozen(table: pd.DataFrame, frozen: dict) -> tuple[pd.Series, pd.DataFrame]:
    """select_variant() with the targets and margin read from reports/frozen_criteria.json."""
    return select_variant(table, frozen["roc_auc_target"], frozen["pr_auc_target"],
                          frozen["min_improvement_margin"])
