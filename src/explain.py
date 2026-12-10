"""
KDD stage 5 (Interpretation): SHAP explanations for the final model.

SHAP (Lundberg & Lee, 2017) splits one prediction into additive contributions,
one per input feature: base value + sum(contributions) = model output.
A positive contribution pushes the customer towards churn, a negative one away.

The model sees one-hot columns (e.g. three Contract columns). Because SHAP
values add up, we sum the columns that came from the same original feature to
report one contribution per business attribute.

Some attributes are almost perfectly collinear: Monthly Charges is nearly the sum
of the prices of the services a customer has, and Total Charges is roughly tenure x
monthly charges. Their individual SHAP values then offset each other and are not
meaningful on their own, so explanations are also summed per attribute GROUP
(config.FEATURE_GROUPS); group_shap() and explain_one(grouped=True) do this.

Important: SHAP explains what the MODEL relies on, not what CAUSES churn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config
from .features import output_feature_names, output_to_input_map
from .metrics import get_score

TREE_MODELS = {"Decision Tree", "Random Forest", "XGBoost"}


class ChurnExplainer:
    """Wraps the right SHAP explainer for whichever model family won."""

    def __init__(self, risk_model, background_X: pd.DataFrame | None = None,
                 n_background: int = 100, background_encoded: np.ndarray | None = None):
        self.risk_model = risk_model
        pipe = risk_model.pipeline
        self.prep = pipe.named_steps["prep"]
        self.clf = pipe.named_steps["clf"]
        self.encoded_names = output_feature_names(self.prep)
        self.owner = output_to_input_map(self.prep)

        if background_encoded is not None:
            bg_enc = np.asarray(background_encoded)
        elif background_X is not None:
            bg = background_X[config.FEATURES].sample(
                min(n_background, len(background_X)), random_state=config.RANDOM_STATE
            )
            bg_enc = self.prep.transform(bg)
        else:
            raise ValueError("Provide either background_X or background_encoded.")
        # 100 encoded training rows; saved by stage 05 so the demo can explain
        # predictions without the raw dataset.
        self.background_encoded = bg_enc

        if risk_model.model_name in TREE_MODELS:
            # Exact and fast for trees. Output unit: log-odds for XGBoost,
            # probability for scikit-learn trees.
            self.explainer = shap.TreeExplainer(self.clf, data=bg_enc,
                                                feature_perturbation="interventional")
            self.unit = "log-odds" if risk_model.model_name == "XGBoost" else "probability"
        elif risk_model.model_name == "Logistic Regression":
            # Exact for linear models. Output unit: log-odds.
            self.explainer = shap.LinearExplainer(self.clf, bg_enc)
            self.unit = "log-odds"
        else:
            # Model-agnostic fallback (KNN, SVM): Kernel SHAP on a k-means summary.
            summary = shap.kmeans(bg_enc, 20)
            self.explainer = shap.KernelExplainer(lambda Z: get_score(self.clf, Z), summary)
            self.unit = "probability" if risk_model.is_probability else "SVM margin"

    # ------------------------------------------------------------------
    @staticmethod
    def _positive_class(values):
        """Normalise SHAP outputs across versions/model types to the churn class."""
        if isinstance(values, list):
            return np.asarray(values[1])
        values = np.asarray(values)
        if values.ndim == 3:
            return values[:, :, 1]
        return values

    def base_value(self) -> float:
        ev = self.explainer.expected_value
        ev = np.atleast_1d(np.asarray(ev, dtype=float))
        return float(ev[-1])

    def encoded_shap(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values per encoded (one-hot) column, shape (n_customers, n_encoded)."""
        X_enc = self.prep.transform(X[config.FEATURES])
        if isinstance(self.explainer, shap.KernelExplainer):
            vals = self.explainer.shap_values(X_enc, nsamples=200, silent=True)
        else:
            vals = self.explainer.shap_values(X_enc)
        return self._positive_class(vals)

    def feature_shap(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values summed back to the 19 original features, shape (n_customers, 19)."""
        enc = self.encoded_shap(X)
        out = {f: enc[:, self.owner == f].sum(axis=1) for f in config.FEATURES}
        return pd.DataFrame(out, index=X.index)

    def group_shap(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values summed per attribute group (config.FEATURE_GROUPS), shape (n_customers, n_groups)."""
        feat = self.feature_shap(X)
        return pd.DataFrame({g: feat[cols].sum(axis=1) for g, cols in config.FEATURE_GROUPS.items()},
                            index=X.index)

    def explain_one(self, row: pd.DataFrame, top_k: int = 8, grouped: bool = True) -> pd.DataFrame:
        """
        Top contributions for one customer, largest absolute effect first.

        grouped=True (default) explains per attribute group with a short description of the
        customer's values; grouped=False explains per original attribute.
        """
        if grouped:
            contrib = self.group_shap(row).iloc[0]
            values = [describe_group(g, row.iloc[0]) for g in contrib.index]
        else:
            contrib = self.feature_shap(row).iloc[0]
            values = [row.iloc[0][f] for f in contrib.index]
        table = pd.DataFrame({
            "feature": contrib.index,
            "value": values,
            "contribution": contrib.values,
        })
        table["direction"] = np.where(table["contribution"] > 0, "raises risk", "lowers risk")
        table = table.reindex(table["contribution"].abs().sort_values(ascending=False).index)
        return table.head(top_k).reset_index(drop=True)


def describe_group(group: str, customer: pd.Series) -> str:
    """Short, readable summary of a customer's values for one attribute group."""
    c = customer
    if group == "Contract":
        return str(c["Contract"])
    if group == "Tenure & total charges":
        return f"{int(c['Tenure Months'])} months, ${float(c['Total Charges']):,.0f} total"
    if group == "Services & monthly charges":
        internet = "no internet" if c["Internet Service"] == "No" else f"{c['Internet Service']} internet"
        addons = sum(c[f] == "Yes" for f in ["Online Security", "Online Backup", "Device Protection",
                                             "Tech Support", "Streaming TV", "Streaming Movies"])
        return f"{internet}, {addons} add-on{'' if addons == 1 else 's'}, ${float(c['Monthly Charges']):.0f}/month"
    if group == "Payment method":
        return str(c["Payment Method"])
    if group == "Paperless billing":
        return str(c["Paperless Billing"])
    if group == "Partner & dependents":
        return f"partner {c['Partner'].lower()}, dependents {c['Dependents'].lower()}"
    if group == "Senior citizen":
        return str(c["Senior Citizen"])
    if group == "Gender":
        return str(c["Gender"])
    return ""
