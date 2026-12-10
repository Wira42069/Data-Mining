"""
Run the whole KDD pipeline in order.

    python scripts/run_all.py            # every stage (about 1.5-2.5 hours with CHURN_N_JOBS=1)
    python scripts/run_all.py --from 4   # resume from stage 04

Stage 02 freezes the success criteria; if they already exist it keeps them
(delete reports/frozen_criteria.json or run stage 02 with --refreeze to reset).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STAGES = [
    ("00", "00_download_data.py", "Get the dataset"),
    ("01", "01_explore_data.py", "Selection and data understanding"),
    ("02", "02_baseline_and_freeze.py", "Split, baselines, freeze criteria"),
    ("03", "03_compare_models.py", "Tune and compare 17 model variants (slow)"),
    ("04", "04_select_and_test.py", "Select, calibrate, single test evaluation"),
    ("05", "05_explain_model.py", "SHAP interpretation"),
    ("06", "06_sensitive_feature_check.py", "Gender / Senior Citizen sensitivity check"),
    ("07", "07_robustness_checks.py", "Robustness checks: nested CV, search budget, LR variants (slow)"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the churn KDD pipeline.")
    parser.add_argument("--from", dest="start", type=int, default=0, help="first stage number to run")
    args = parser.parse_args()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for number, script, title in STAGES:
        if int(number) < args.start:
            continue
        print(f"\n=== Stage {number}: {title} ===", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, str(SCRIPTS / script)], env=env)
        if result.returncode != 0:
            sys.exit(f"Stage {number} failed (exit code {result.returncode}). Fix it and rerun with --from {int(number)}")
        print(f"--- stage {number} finished in {time.time() - t0:.0f}s", flush=True)
    print("\nAll stages complete. Start the demo with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
