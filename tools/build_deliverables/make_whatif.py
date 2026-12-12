"""
Compute the numbers the report, slides and demo script quote from the demo, and save them as
whatif.json next to this script:

  * the what-if example (Profile A on a two-year contract with automatic card payment);
  * the retention value estimate of the four call plans on the test customers, with the
    demo's default (illustrative) assumptions, scaled to 1,000 customers.

Usage (project virtual environment): python tools/build_deliverables/make_whatif.py <project_root>
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from src import config  # noqa: E402
from src.data import load_split  # noqa: E402
from src.profiles import profiles_frame  # noqa: E402
from src.scoring import CampaignAssumptions, compare_call_strategies, score_customers  # noqa: E402

model = joblib.load(config.FINAL_MODEL_PATH)
customer = profiles_frame().iloc[[0]].copy()
before = float(model.predict_proba(customer)[0])
customer["Contract"], customer["Payment Method"] = "Two year", "Credit card (automatic)"
after = float(model.predict_proba(customer)[0])

_, X_test, _, _ = load_split()
scored = score_customers(model, X_test.reset_index(drop=True))
assumptions = CampaignAssumptions()
plans = compare_call_strategies(scored, assumptions)
scale = 1000 / len(scored)
value = [{"plan": r.plan, "customers_called_per_1000": round(r.customers_called * scale),
          "expected_churners_reached_per_1000": round(r.expected_churners_reached * scale, 1),
          "net_value_per_1000": round(r.net_value * scale)} for r in plans.itertuples()]

result = {"before": before, "before_label": model.risk_label(before),
          "after": after, "after_label": model.risk_label(after),
          "change": "Contract -> Two year, Payment Method -> Credit card (automatic)",
          "value_assumptions": asdict(assumptions),
          "value_note": "Test customers scored by the final model; default demo assumptions (illustrative, not results).",
          "value_plans": value}
out = Path(__file__).with_name("whatif.json")
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(f"Profile A: {before:.0%} -> {after:.0%} ({result['after_label']}); saved {out}")
for v in value:
    print(f"  {v['plan']:<45} calls/1000 {v['customers_called_per_1000']:>4}  net ${v['net_value_per_1000']:,}")
