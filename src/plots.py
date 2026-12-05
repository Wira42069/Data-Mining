"""
Shared chart style so every figure in the report and slides looks the same.

Colours follow a colour-blind-checked categorical order. Identity is never
carried by colour alone: every multi-series chart also has a legend.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

# Categorical slots in fixed order (never cycled).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"

STAYED_COLOR, CHURNED_COLOR = BLUE, ORANGE

# One colour per model, same in every chart.
MODEL_COLORS = {
    "Logistic Regression": BLUE,
    "Decision Tree": ORANGE,
    "Random Forest": AQUA,
    "SVM": YELLOW,
    "KNN": MAGENTA,
    "XGBoost": GREEN,
    "Dummy (stratified)": NEUTRAL,
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    })


def save(fig, name: str) -> None:
    """Save a figure as PNG into reports/figures and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", facecolor="white")
    plt.close(fig)
