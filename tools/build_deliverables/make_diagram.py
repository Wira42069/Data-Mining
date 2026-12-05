"""Draw the KDD workflow diagram used in the report (Chapter 3) and the slides."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(sys.argv[1])
INK, INK2, BLUE, ORANGE, AQUA = "#191919", "#555555", "#257de0", "#f47230", "#00b894"
FILL = "#eef5fd"

stages = [
    ("1  Selection", ["IBM Telco file", "7,043 customers, 33 cols", "Drop IDs, location,", "4 leakage columns"]),
    ("2  Preprocessing", ["Fix 11 blank", "Total Charges (= 0)", "Trim text, 0/1 target", "Stratified 80/20 split"]),
    ("3  Transformation", ["One-hot encode 16", "categoricals; scale 3", "numerics; SMOTENC", "inside each CV fold"]),
    ("4  Data Mining", ["6 classifiers x 3", "imbalance strategies", "= 17 variants, tuned", "with 5-fold CV"]),
    ("5  Interpretation /\n    Evaluation", ["Frozen rule picks model", "Calibrate, test once", "SHAP explanations", "Streamlit demo"]),
]

fig, ax = plt.subplots(figsize=(13.6, 3.9))
ax.set_xlim(0, 13.5)
ax.set_ylim(-0.45, 3.3)
ax.axis("off")
w, h, gap, y0 = 2.25, 2.55, 0.42, 0.55
for i, (title, lines) in enumerate(stages):
    x = 0.2 + i * (w + gap)
    color = ORANGE if i == 3 else BLUE
    box = FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                         linewidth=1.6, edgecolor=color, facecolor=FILL if i != 3 else "#fdf0e9")
    ax.add_patch(box)
    ax.text(x + 0.14, y0 + h - 0.22, title, ha="left", va="top", fontsize=11.5,
            fontweight="semibold", color=INK, family="Segoe UI")
    for j, line in enumerate(lines):
        ax.text(x + 0.14, y0 + h - 0.95 - j * 0.36, line, ha="left", va="top", fontsize=9.6,
                color=INK2, family="Segoe UI")
    if i < len(stages) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.03, y0 + h / 2), (x + w + gap - 0.03, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=14, color=INK2, linewidth=1.4))
# iteration arrow back from evaluation to selection
ax.add_patch(FancyArrowPatch((0.2 + 4 * (w + gap) + w / 2, y0 - 0.04), (0.2 + w / 2, y0 - 0.04),
                             connectionstyle="arc3,rad=-0.10", arrowstyle="-|>", mutation_scale=12,
                             color="#9c9c9c", linewidth=1.1, linestyle=(0, (4, 3))))
ax.text(6.6, -0.38, "Iterate when evaluation shows a problem (KDD is not one-way)", ha="center",
        fontsize=9, color=INK2, family="Segoe UI")
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print("saved", OUT)
