"""
KDD stage 3: Transformation.

Every model pipeline transforms the data in two steps (src/models.py):

    scale_num  build_numeric_scaler(): z-scores the numeric columns and passes the
               categorical columns through unchanged (as a DataFrame)
    [smote]    SMOTENC, only for the oversampling strategy
    prep       build_cat_encoder(): one-hot encodes the categorical columns and
               passes the (already scaled) numeric columns through

Scaling BEFORE SMOTENC matters: SMOTENC finds neighbours with a distance that mixes
numeric differences and categorical mismatches. Unscaled, Total Charges (SD about
$2,280) would dominate that distance, and the synthetic customers would be built
from "neighbours" that only share a similar total bill.

Both steps sit inside the pipeline, so they are refitted on the training part of
each cross-validation fold and never see validation or test rows. Columns that are
not listed (Monthly Charges, Gender, Senior Citizen: kept in the data, not used by
the model) are dropped by the first step.

build_preprocessor() is the equivalent single step (scale + one-hot), kept for the
tests and for simple uses.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def _columns(categorical, numeric):
    categorical = config.CATEGORICAL_FEATURES if categorical is None else list(categorical)
    numeric = config.NUMERIC_FEATURES if numeric is None else list(numeric)
    return categorical, numeric


def _one_hot() -> OneHotEncoder:
    # drop="if_binary" keeps one column for Yes/No features (e.g. Partner_Yes) and one
    # column per level for multi-level features (e.g. Contract).
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)


def build_preprocessor(categorical: list[str] | None = None,
                       numeric: list[str] | None = None) -> ColumnTransformer:
    """One step: z-score numerics and one-hot encode categoricals (dense float matrix)."""
    categorical, numeric = _columns(categorical, numeric)
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric), ("cat", _one_hot(), categorical)],
        verbose_feature_names_out=False,
    )


def build_numeric_scaler(categorical: list[str] | None = None,
                         numeric: list[str] | None = None) -> ColumnTransformer:
    """Step 1: z-score numerics, keep categoricals as text, output a DataFrame."""
    categorical, numeric = _columns(categorical, numeric)
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric), ("cat", "passthrough", categorical)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_cat_encoder(categorical: list[str] | None = None,
                      numeric: list[str] | None = None) -> ColumnTransformer:
    """Step 2: one-hot encode categoricals, pass the scaled numerics through."""
    categorical, numeric = _columns(categorical, numeric)
    return ColumnTransformer(
        transformers=[("num", "passthrough", numeric), ("cat", _one_hot(), categorical)],
        verbose_feature_names_out=False,
    )


def output_feature_names(fitted_preprocessor) -> list[str]:
    """Names of the encoded columns, e.g. 'Contract_Month-to-month'."""
    return list(fitted_preprocessor.get_feature_names_out())


def output_to_input_map(fitted_preprocessor) -> np.ndarray:
    """
    For every encoded column, the original attribute it came from.

    Used to add up the SHAP values of all one-hot columns of one attribute (for
    example the three Contract columns) into a single value. SHAP values are
    additive, so this sum is exact. Works for build_preprocessor(),
    build_cat_encoder() and InferencePreprocessor, with any column lists.
    """
    if isinstance(fitted_preprocessor, InferencePreprocessor):
        fitted_preprocessor = fitted_preprocessor.encoder
    owners: list[str] = []
    for name, transformer, columns in fitted_preprocessor.transformers_:
        if name == "remainder" or (isinstance(transformer, str) and transformer == "drop"):
            continue
        if len(columns) == 0:
            continue
        if isinstance(transformer, OneHotEncoder):
            drops = transformer.drop_idx_
            drops = [None] * len(transformer.categories_) if drops is None else drops
            for feature, cats, drop_idx in zip(transformer.feature_names_in_, transformer.categories_, drops):
                owners.extend([feature] * (len(cats) - (0 if drop_idx is None else 1)))
        else:  # StandardScaler or passthrough: one output column per input column
            owners.extend(list(columns))
    names = output_feature_names(fitted_preprocessor)
    if len(owners) != len(names):
        raise ValueError(f"Feature mapping is out of sync with the encoder ({len(owners)} vs {len(names)})")
    return np.array(owners)


class InferencePreprocessor:
    """
    The transformation a fitted pipeline applies to NEW customers. SMOTENC is skipped,
    because it only resamples training data. The SHAP explainer uses this to get the
    encoded input of the final classifier.
    """

    def __init__(self, steps: list):
        if not steps:
            raise ValueError("A pipeline needs at least one transformation step")
        self.steps = steps            # fitted transformers, applied in order
        self.encoder = steps[-1]      # the step that produces the encoded columns

    def transform(self, X) -> np.ndarray:
        for step in self.steps:
            X = step.transform(X)
        return np.asarray(X, dtype=float)

    def get_feature_names_out(self):
        return self.encoder.get_feature_names_out()


def extract_inference_preprocessor(fitted_pipeline) -> InferencePreprocessor:
    """Fitted transformation steps of a pipeline, in order, without resampling or the classifier."""
    return InferencePreprocessor([step for name, step in fitted_pipeline.steps
                                  if name not in ("smote", "clf")])
