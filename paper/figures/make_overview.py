"""Figure 1 (schematic with analytic fields; no experimental data).
(a) where closed-loop logs lie in the (state, action-deviation) plane; (b) one-step error of a surrogate trained on
them; (c) one-step error after debiasing its action response. Error = |predicted - true next state|.
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.ndimage import gaussian_filter

n = 240
q = np.linspace(-1, 1, n); d = np.linspace(-1, 1, n)
Q, D = np.meshgrid(q, d)
gain = 1 + 0.35 * Q                   # true response slope, varies mildly with the state
h = 0.03 + 0.03 * Q ** 2              # small on-graph error
err_sur = np.abs(h + D * (gain - 0.15))         # surrogate learned a response ~0.15 of the truth
err_deb = np.abs(h + D * (gain - 1.0))          # debiased: constant G = mean response
band = 0.12
rng = np.random.default_rng(4)
lq = np.clip(rng.normal(0, 0.33, 5000), -0.95, 0.95); ld = rng.normal(0, 0.045, 5000)
H, _, _ = np.histogram2d(ld, lq, bins=[n, n], range=[[-1, 1], [-1, 1]])
H = gaussian_filter(H, 3.0); H = H / H.max()
qx = rng.uniform(0.45, 0.9, 9); qd = rng.uniform(0.5, 0.88, 9)

fig = plt.figure(figsize=(5.5, 1.36))
W, Hh, y0 = 0.225, 0.66, 0.135
xs = [0.06, 0.365, 0.67]
axs = [fig.add_axes([x, y0, W, Hh]) for x in xs]
ext = [-1, 1, -1, 1]
cm = plt.get_cmap("magma")
axs[0].imshow(H, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.05, aspect="auto")
for ax, E in zip(axs[1:], [err_sur, err_deb]):
    ax.imshow(E, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=1.15, aspect="auto")
    ax.add_patch(Rectangle((-1, -band * 1.3), 2, 2 * band * 1.3, fill=False, ec="white", lw=0.6, ls=(0, (2, 1.5))))
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.5); s.set_color("#444444")
    ax.scatter(qx, qd, marker="x", s=11, lw=0.85, color=QUERY, zorder=4)
    ax.set_xlabel("state $q$", labelpad=1.5, fontsize=6.9)
axs[0].set_ylabel(r"action deviation $\delta$", labelpad=1.5, fontsize=6.9)
axs[0].axhline(0, color="#444444", lw=0.4, ls=":")
axs[0].text(-0.9, -0.22, "logged", fontsize=6.4, color="#333333", va="top")
axs[0].text(0.38, 0.94, "queries", fontsize=6.4, color=QUERY, va="top", ha="right")
axs[1].text(-0.9, -0.2, "logs", fontsize=6.0, color="white", va="top")
def head(x0, x1, txt, sub):
    fig.text((x0 + x1) / 2, 0.82, txt, ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#1a1a1a")
head(xs[0], xs[0] + W, "(a) Closed-loop logs", "actions near the incumbent's")
head(xs[1], xs[1] + W, "(b) Surrogate trained on them", "error of its prediction")
head(xs[2], xs[2] + W, "(c) Debiased from the logs", r"error after replacing its response")
def arrow(x0, x1, y, txt):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#444444"))
    fig.text((x0 + x1) / 2, y + 0.035, txt, ha="center", va="bottom", fontsize=6.3, color="#444444", linespacing=1.1)
arrow(xs[0] + W + 0.012, xs[1] - 0.012, y0 + Hh / 2, "train")
arrow(xs[1] + W + 0.012, xs[2] - 0.012, y0 + Hh / 2, "debias")
cax = fig.add_axes([0.915, y0, 0.009, Hh])
cb = plt.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1.15)), cax=cax)
cb.set_ticks([]); cb.outline.set_linewidth(0.4)
cax.text(0.5, 1.025, "large", transform=cax.transAxes, ha="center", va="bottom", fontsize=5.9)
cax.text(0.5, -0.025, "small", transform=cax.transAxes, ha="center", va="top", fontsize=5.9)
cax.text(2.8, 0.5, "prediction error", transform=cax.transAxes, rotation=90, ha="center", va="center", fontsize=6.2)
fig.savefig(OUT / "overview.pdf"); fig.savefig(OUT / "png" / "overview.png", dpi=300)
