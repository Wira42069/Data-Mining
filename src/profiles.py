"""
Two made-up customers used to illustrate the model in the SHAP stage, the demo
app and the notebook. They are hypothetical on purpose: we do not publish real
rows from the dataset.
"""
import pandas as pd

from . import config

EXAMPLE_PROFILES = {
    # New, month-to-month fibre customer paying by electronic check.
    "Profile A - new fibre customer": {
        "Tenure Months": 3, "Monthly Charges": 89.0, "Total Charges": 267.0,
        "Gender": "Female", "Senior Citizen": "No", "Partner": "No", "Dependents": "No",
        "Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "Fiber optic",
        "Online Security": "No", "Online Backup": "No", "Device Protection": "No",
        "Tech Support": "No", "Streaming TV": "Yes", "Streaming Movies": "No",
        "Contract": "Month-to-month", "Paperless Billing": "Yes", "Payment Method": "Electronic check",
    },
    # Long-standing two-year DSL customer on automatic payment.
    "Profile B - loyal DSL customer": {
        "Tenure Months": 60, "Monthly Charges": 65.0, "Total Charges": 3900.0,
        "Gender": "Male", "Senior Citizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "Phone Service": "Yes", "Multiple Lines": "Yes", "Internet Service": "DSL",
        "Online Security": "Yes", "Online Backup": "Yes", "Device Protection": "No",
        "Tech Support": "Yes", "Streaming TV": "No", "Streaming Movies": "No",
        "Contract": "Two year", "Paperless Billing": "No", "Payment Method": "Credit card (automatic)",
    },
}


def profiles_frame() -> pd.DataFrame:
    """The example profiles as a DataFrame with the model's column order."""
    return pd.DataFrame.from_dict(EXAMPLE_PROFILES, orient="index")[config.FEATURES]
