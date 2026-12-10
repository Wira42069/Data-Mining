"""Shared fixtures. Run the suite from the project root:  python -m pytest"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

SAMPLE_CSV = ROOT / "app" / "sample_customers.csv"


@pytest.fixture(scope="session")
def model():
    if not config.FINAL_MODEL_PATH.exists():
        pytest.skip("models/final_model.joblib missing; run scripts/run_all.py first")
    return joblib.load(config.FINAL_MODEL_PATH)


@pytest.fixture(scope="session")
def explainer(model):
    import numpy as np
    from src.explain import ChurnExplainer
    if not config.SHAP_BACKGROUND_PATH.exists():
        pytest.skip("models/shap_background.npz missing; run scripts/05_explain_model.py first")
    return ChurnExplainer(model, background_encoded=np.load(config.SHAP_BACKGROUND_PATH)["bg_enc"])


@pytest.fixture(scope="session")
def raw_data():
    if not config.RAW_DATA_PATH.exists():
        pytest.skip("dataset missing; run scripts/00_download_data.py first")
    from src.data import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def sample_customers() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)
