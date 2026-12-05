"""Fill the results section of README.md from the pipeline outputs. Usage: python fill_readme.py <project_root>"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
TAB = ROOT / "reports" / "tables"
tr = json.loads((ROOT / "reports" / "test_results.json").read_text())
fz = json.loads((ROOT / "reports" / "frozen_criteria.json").read_text())
gains = pd.read_csv(TAB / "test_gains.csv").set_index("top_share_contacted")
imp = pd.read_csv(TAB / "shap_group_importance.csv")
t, ci = tr["test"], tr["test_ci95"]


def v(name):
    """Variant name without '|', which would break a Markdown table."""
    return name.replace(" | ", " + ")


def rng(key, d=3):
    return f"{ci[key][0]:.{d}f}–{ci[key][1]:.{d}f}"


finding = (
    f"No variant beat plain Logistic Regression by more than the frozen margin "
    f"({tr['margin']:.3f}): the best, {v(tr['top_cv_variant'])}, gained {tr['gain_top_vs_lr']:+.3f}. " +
    ("The top variant is itself a tuned Logistic Regression, so it was selected."
     if tr["top_cv_variant"] == tr["selected_variant"] else
     "By the frozen rule the most interpretable tied variant was selected.")
    if not tr["top_beats_lr_by_margin"] else
    f"{v(tr['top_cv_variant'])} beat plain Logistic Regression by {tr['gain_top_vs_lr']:+.3f}, more than the "
    f"frozen margin ({tr['margin']:.3f})."
)
section = f"""<!-- RESULTS -->
## Results at a glance

| | |
|---|---|
| Selected model | **{v(tr['selected_variant'])}** (frozen selection rule) |
| Best cross-validated variant | {v(tr['top_cv_variant'])} – recall at 70% precision {tr['cv_recall_at_floor_top']:.3f} |
| Test recall at 70% precision | {t['recall_at_floor']:.3f} (95% CI {rng('recall_at_floor')}) |
| Test precision / recall at the frozen threshold | {t['precision_at_threshold']:.3f} / {t['recall_at_threshold']:.3f} ({t['true_positives']} of {t['flagged']} flagged customers churned) |
| Test ROC-AUC / PR-AUC | {t['roc_auc']:.3f} / {t['pr_auc']:.3f} |
| Calling the riskiest 20% | reaches {gains.loc[0.2, 'share_of_churners_reached']:.0%} of all churners ({gains.loc[0.2, 'lift']:.1f}× random) |
| Strongest drivers (SHAP, attribute groups) | {', '.join(imp.group.head(4))} |

{finding} Test figures come from a single evaluation of {t['customers']:,} held-out customers
({t['churners']} churners) with 1,000-sample bootstrap confidence intervals. Full discussion:
`deliverables/Final_Report_Churn_Prediction.pdf`.
<!-- /RESULTS -->"""

readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
if "<!-- /RESULTS -->" in text:
    text = re.sub(r"<!-- RESULTS -->.*?<!-- /RESULTS -->", lambda _: section, text, flags=re.S)
else:
    text = text.replace("<!-- RESULTS -->", section)
readme.write_text(text, encoding="utf-8")
print("README results section updated")
