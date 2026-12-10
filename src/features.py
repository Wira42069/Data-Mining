"""
KDD stage 3: Transformation.

build_preprocessor() returns an UNFITTED ColumnTransformer that one-hot encodes
the 16 categorical columns and standardises the 3 numeric columns. It is placed
inside every model pipeline, so it is refitted on the training part of each
cross-validation fold and never sees validation or test rows.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor(categorical: list[str] | None = None,
                       numeric: list[str] | None = None) -> ColumnTransformer:
    """
    One-hot encode categoricals, z-score numerics. Output is a dense float matrix.

    `categorical` / `numeric` override the column lists. They are used only by the
    checks that drop attributes (stage 06 drops Gender and Senior Citizen, stage 07
    drops Total Charges or Monthly Charges); columns not listed are ignored.
    """
    categorical = config.CATEGORICAL_FEATURES if categorical is None else categorical
    numeric = config.NUMERIC_FEATURES if numeric is None else numeric
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            (
                "cat",
                # drop="if_binary" keeps one column for Yes/No features (e.g. Partner_Yes)
                # and one column per level for multi-level features (e.g. Contract).
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def output_feature_names(fitted_preprocessor: ColumnTransformer) -> list[str]:
    """Names of the encoded columns, e.g. 'Contract_Month-to-month'."""
    return list(fitted_preprocessor.get_feature_names_out())


def output_to_input_map(fitted_preprocessor: ColumnTransformer) -> np.ndarray:
    """
    For every encoded column, the original feature it came from.

    Used to add up the SHAP values of all one-hot columns of one feature
    (for example the three Contract columns) into a single value per feature.
    SHAP values are additive, so this sum is exact.
    """
    # Read the column lists from the fitted transformers themselves, so the mapping
    # also works when build_preprocessor() was given a subset of the categoricals.
    owners: list[str] = list(fitted_preprocessor.named_transformers_["num"].feature_names_in_)
    encoder: OneHotEncoder = fitted_preprocessor.named_transformers_["cat"]
    drop_idx_all = encoder.drop_idx_ if encoder.drop_idx_ is not None else [None] * len(encoder.categories_)
    for feature, cats, drop_idx in zip(
        encoder.feature_names_in_, encoder.categories_, drop_idx_all
    ):
        n_out = len(cats) - (0 if drop_idx is None else 1)
        owners.extend([feature] * n_out)
    names = output_feature_names(fitted_preprocessor)
    assert len(owners) == len(names), "Feature mapping is out of sync with the encoder"
    return np.array(owners)
