"""Shared figure style: one fixed colour per method (validated reference palette, fixed order),
recessive grid, thin marks.  Colour follows the method, never its rank."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIG, exist_ok=True)

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8985"
INK = "#0b0b0b"
INK2 = "#52514e"

METHOD_COLOR = {
    "DAS": SLOTS[0], "Capon": SLOTS[1], "MUSIC": SLOTS[2], "MinNorm": SLOTS[3],
    "Root-MUSIC": SLOTS[4], "LP (Pisarenko)": SLOTS[5], "DML": SLOTS[6], "ESPRIT": SLOTS[7],
    "Root-MinNorm": GRAY, "SML": "#3b3a37", "KerberosSDR built-in": "#b5b3ad",
}
ENV_COLOR = {1: SLOTS[0], 2: SLOTS[1], 3: SLOTS[2], 5: SLOTS[6]}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p)
    plt.close(fig)
    return p
