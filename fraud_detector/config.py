"""Umumiy sozlamalar: ranglar, model nomlari, natijalar papkasi."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # grafiklar fayllarga chiziladi, oyna ochilmaydi
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════
#  RANGLAR (GitHub dark uslubi)
# ══════════════════════════════════════════════════════
BG_DARK      = "#0d1117"
BG_CARD      = "#161b22"
BG_BORDER    = "#30363d"
ACCENT_BLUE  = "#58a6ff"
ACCENT_GREEN = "#3fb950"
ACCENT_RED   = "#f85149"
ACCENT_YELL  = "#d29922"
ACCENT_PURP  = "#bc8cff"
TEXT_MAIN    = "#e6edf3"
TEXT_MUTED   = "#8b949e"
TEXT_WHITE   = "#ffffff"

MODEL_COLORS = {
    "Logistic Regression": "#58a6ff",
    "Decision Tree":       "#f0883e",
    "Random Forest":       "#3fb950",
    "XGBoost":             "#f85149",
    "LightGBM":            "#bc8cff",
}
MODEL_NAMES = list(MODEL_COLORS)

RANDOM_STATE = 42

plt.rcParams.update({
    'figure.facecolor': '#161b22',
    'axes.facecolor':   '#0d1117',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#e6edf3',
    'text.color':       '#e6edf3',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'grid.color':       '#21262d',
    'grid.alpha':       0.5,
    'legend.facecolor': '#161b22',
    'legend.edgecolor': '#30363d',
})

# ══════════════════════════════════════════════════════
#  PAPKALAR
# ══════════════════════════════════════════════════════
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_DIR / "data" / "creditcard.csv"


def get_output_dir(path=None):
    """Natijalar papkasi.

    Tartib: berilgan `path` -> FRAUD_OUTPUT_DIR muhit o'zgaruvchisi ->
    loyiha ichidagi `results/` papkasi.
    """
    out = Path(path or os.environ.get("FRAUD_OUTPUT_DIR") or PROJECT_DIR / "results")
    out.mkdir(parents=True, exist_ok=True)
    return out
