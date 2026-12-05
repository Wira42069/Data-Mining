"""
Compute the demo's what-if example (Profile A on a two-year contract with automatic card
payment) and save it as whatif.json next to this script; build_report.py and
build_slides.py quote it.

Usage (project virtual environment): python tools/build_deliverables/make_whatif.py <project_root>
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from src import config  # noqa: E402
from src.profiles import profiles_frame  # noqa: E402

model = joblib.load(config.FINAL_MODEL_PATH)
customer = profiles_frame().iloc[[0]].copy()
before = float(model.predict_proba(customer)[0])
customer["Contract"], customer["Payment Method"] = "Two year", "Credit card (automatic)"
after = float(model.predict_proba(customer)[0])

result = {"before": before, "before_label": model.risk_label(before),
          "after": after, "after_label": model.risk_label(after),
          "change": "Contract -> Two year, Payment Method -> Credit card (automatic)"}
out = Path(__file__).with_name("whatif.json")
out.write_text(json.dumps(result, indent=2))
print(f"Profile A: {before:.0%} -> {after:.0%} ({result['after_label']}); saved {out}")
