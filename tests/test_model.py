"""The saved final model behaves as documented in the report."""
import json

import numpy as np

from src import config
from src.profiles import profiles_frame


def test_model_metadata(model):
    assert model.name.startswith("Logistic Regression")
    assert model.precision_floor == config.PRECISION_FLOOR
    assert 0 < model.threshold_medium < model.threshold_high < 1


def test_probabilities_are_valid(model, sample_customers):
    p = model.predict_proba(sample_customers[config.FEATURES])
    assert p.shape == (len(sample_customers),)
    assert np.all((p >= 0) & (p <= 1))


def test_example_profiles_land_in_the_expected_risk_bands(model):
    p = model.predict_proba(profiles_frame())
    labels = [model.risk_label(x) for x in p]
    assert labels == ["High", "Low"], f"probabilities {p}"


def test_risk_label_boundaries(model):
    assert model.risk_label(model.threshold_high) == "High"
    assert model.risk_label(np.nextafter(model.threshold_high, 0)) == "Medium"
    assert model.risk_label(model.threshold_medium) == "Medium"
    assert model.risk_label(0.0) == "Low"


def test_saved_test_results_match_the_model(model):
    if not config.TEST_RESULTS_PATH.exists():
        return
    results = json.loads(config.TEST_RESULTS_PATH.read_text())
    assert results["selected_variant"] == model.name
