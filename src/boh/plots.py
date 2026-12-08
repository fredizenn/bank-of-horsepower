"""Shared figure style, so every chart in the project reads as one system."""

from pathlib import Path

import matplotlib.pyplot as plt

from boh.data import ROOT

FIGURES_DIR = ROOT / "reports" / "figures"

# Categorical slots, in fixed order: an entity keeps its colour across charts.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#9c9c9c"
TEXT, TEXT_MUTED = "#191919", "#666666"


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (8, 4),
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.edgecolor": GREY,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.grid.axis": "y",
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return path
