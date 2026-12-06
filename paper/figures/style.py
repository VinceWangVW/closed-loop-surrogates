import matplotlib as mpl
from pathlib import Path
mpl.use("Agg")
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.8,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.6,
    "axes.linewidth": 0.55, "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": "#111111", "text.color": "#111111",
    "axes.titlelocation": "left", "axes.titlepad": 3.5, "axes.titleweight": "normal",
    "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.pad_inches": 0.02, "savefig.dpi": 200,
})
# semantic colors (shared with the TikZ overview)
TRUE, SUR, DEB, QUERY, HARM, LOG = "#1a1a1a", "#3B6FB6", "#14866D", "#E07A1F", "#C0392B", "#a0a0a0"
SAFE, NEAR, TIE = "#cfcfcf", "#14866D", "#ececec"
# platform palette (Paul Tol, avoiding the semantic hues)
PLAT = {"P1": "#332288", "P2": "#DDAA33", "P3": "#44AA99", "P4": "#AA3377"}
PNAME = {"P1": "P1 lin. RD", "P2": "P2 cubic RD", "P3": "P3 Burgers", "P4": "P4 KS"}
GRID = "#ebebeb"
def panel_label(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")

# Results are input-only, generated figures go into a separate directory.
import os

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("PDE_PAPER_RESULTS", ROOT / "results"))
DATA = RESULTS / "figures"
OUT = Path(os.environ.get("PDE_PAPER_FIGURE_DIR", ROOT / "build" / "paper" / "figures"))
(OUT / "png").mkdir(parents=True, exist_ok=True)
