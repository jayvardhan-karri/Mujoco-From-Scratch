"""Shared Matplotlib look for the chapter 11 figures (purely cosmetic).

Usage:  import plotstyle; plotstyle.use()   -> then plot as usual.
IMG is the folder the lesson images are saved to.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")  # draw to files only (no window needed)

IMG = Path(__file__).resolve().parents[2] / "site" / "img" / "ch11"
IMG.mkdir(parents=True, exist_ok=True)

# a colour-blind-friendly categorical palette, always used in this order
COLORS = ["#257de0", "#f47230", "#00b894", "#d28e05", "#e24d8b", "#008a17", "#6a4ce2", "#ec4647"]
REF = "#666666"  # colour for reference / setpoint lines


def use():
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.8,
        "axes.edgecolor": "#c2c2c2",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.labelcolor": "#333333",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "lines.linewidth": 1.8,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "savefig.bbox": "tight",
    })
