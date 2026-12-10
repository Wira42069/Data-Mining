"""Preprocessing column bookkeeping and the SHAP explanations built on it."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import build_preprocessor, output_feature_names, output_to_input_map
from src.profiles import profiles_frame


def _toy_frame(n=40, seed=0):
    rng = np.random.default_rng(seed)
    data = {c: rng.uniform(0, 100, n) for c in config.NUMERIC_FEATURES}
    for c in config.CATEGORICAL_FEATURES:
        data[c] = rng.choice(["Yes", "No", "Maybe"] if c == "Contract" else ["Yes", "No"], n)
    return pd.DataFrame(data)[config.FEATURES]


def test_output_map_covers_every_encoded_column():
    X = _toy_frame()
    prep = build_preprocessor().fit(X)
    owner = output_to_input_map(prep)
    assert len(owner) == len(output_feature_names(prep)) == prep.transform(X).shape[1]
    assert set(owner) == set(config.FEATURES)
    # Binary columns are dropped to one dummy; the three-level column keeps three.
    assert (owner == "Contract").sum() == 3 and (owner == "Gender").sum() == 1


def test_output_map_follows_a_reduced_column_list():
    """Stage 06/07 fit preprocessors without some columns; the map must follow them."""
    numeric = [c for c in config.NUMERIC_FEATURES if c != "Total Charges"]
    categorical = [c for c in config.CATEGORICAL_FEATURES if c != "Gender"]
    X = _toy_frame()[numeric + categorical]
    prep = build_preprocessor(categorical, numeric).fit(X)
    owner = output_to_input_map(prep)
    assert len(owner) == prep.transform(X).shape[1]
    assert "Total Charges" not in owner and "Gender" not in owner
    assert owner[0] == numeric[0]


def test_background_file_matches_the_model(model, explainer):
    bg = explainer.background_encoded
    assert bg.shape == (100, len(explainer.encoded_names))


def test_shap_values_add_up_to_the_model_score(model, explainer):
    """Additivity: base value + sum of group contributions = the model's raw score (log-odds)."""
    X = profiles_frame()
    groups = explainer.group_shap(X)
    assert list(groups.columns) == list(config.FEATURE_GROUPS)
    clf = model.pipeline.named_steps["clf"]
    raw = clf.decision_function(model.pipeline.named_steps["prep"].transform(X))
    np.testing.assert_allclose(explainer.base_value() + groups.sum(axis=1), raw, atol=1e-6)


def test_explain_one_ranks_by_absolute_effect(explainer):
    table = explainer.explain_one(profiles_frame().iloc[[0]], top_k=5)
    assert len(table) == 5
    effects = table["contribution"].abs().to_numpy()
    assert np.all(effects[:-1] >= effects[1:])
    assert set(table["direction"]) <= {"raises risk", "lowers risk"}
