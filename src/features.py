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


def build_preprocessor(categorical: list[str] | None = None) -> ColumnTransformer:
    """
    One-hot encode categoricals, z-score numerics. Output is a dense float matrix.

    `categorical` overrides the categorical column list (used only by the
    sensitive-attribute check, which drops Gender and Senior Citizen).
    """
    categorical = config.CATEGORICAL_FEATURES if categorical is None else categorical
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), config.NUMERIC_FEATURES),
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
    owners: list[str] = list(config.NUMERIC_FEATURES)
    encoder: OneHotEncoder = fitted_preprocessor.named_transformers_["cat"]
    for feature, cats, drop_idx in zip(
        config.CATEGORICAL_FEATURES, encoder.categories_, encoder.drop_idx_
    ):
        n_out = len(cats) - (0 if drop_idx is None else 1)
        owners.extend([feature] * n_out)
    names = output_feature_names(fitted_preprocessor)
    assert len(owners) == len(names), "Feature mapping is out of sync with the encoder"
    return np.array(owners)
