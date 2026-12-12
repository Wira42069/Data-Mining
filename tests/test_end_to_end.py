"""Synthetic end-to-end smoke test: data -> pipeline -> calibration -> threshold -> explanation.

Runs without the real dataset, so it also works on a fresh checkout."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config
from src.explain import ChurnExplainer
from src.final_model import ChurnRiskModel, fit_calibrator
from src.metrics import recall_at_precision_floor, threshold_at_precision_floor
from src.models import build_pipeline


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.25, 0.25])
    tenure = rng.integers(0, 73, n)
    rows = {"Tenure Months": tenure, "Contract": contract}
    for c in config.ALL_CATEGORICAL_FEATURES:
        if c not in rows:
            rows[c] = rng.choice(["Yes", "No"], n)
    rows["Monthly Charges"] = rng.uniform(20, 110, n)
    rows["Total Charges"] = tenure * rows["Monthly Charges"]
    logit = -1 + 1.5 * (contract == "Month-to-month") - 0.04 * tenure
    y = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(rows)[config.ALL_FEATURES], pd.Series(y)


def test_pipeline_end_to_end_on_synthetic_data():
    X, y = _synthetic()
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    pipe = build_pipeline("Logistic Regression", "smote").set_params(clf__C=1.0)
    oof = cross_val_predict(pipe, X[config.FEATURES], y, cv=folds, method="predict_proba")[:, 1]
    calibrator = fit_calibrator(oof, y.values, is_probability=True)
    pipe.fit(X[config.FEATURES], y)
    model = ChurnRiskModel(name="Logistic Regression | SMOTENC", model_name="Logistic Regression",
                           strategy="smote", pipeline=pipe, calibrator=calibrator, is_probability=True,
                           threshold_high=np.nan, threshold_medium=float(y.mean()), precision_floor=0.5)
    cal = model.calibrate_raw(oof)
    model.threshold_high = threshold_at_precision_floor(y, cal, 0.5)
    assert np.isfinite(model.threshold_high)
    assert (y[cal >= model.threshold_high]).mean() >= 0.5
    assert recall_at_precision_floor(y, cal, 0.5) > 0
    # Calibrated probabilities average close to the churn rate.
    assert abs(cal.mean() - y.mean()) < 0.05
    explainer = ChurnExplainer(model, X)
    table = explainer.explain_one(X.iloc[[0]], top_k=3)
    assert len(table) == 3
    # The strongest true signal (contract / tenure) dominates the global importance.
    groups = explainer.group_shap(X).abs().mean().sort_values(ascending=False)
    assert groups.index[0] in ("Contract", "Tenure & total charges")
