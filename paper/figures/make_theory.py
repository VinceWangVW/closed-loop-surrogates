"""Figure 5 (theory).
(a) Share of the surrogate's optimistic misestimate carried by the response term vs. the anchor term, for every harmful
DPC design priced on fresh seeds: natural designs on the natural surrogate and redesigns on the debiased surrogate
(E11T reprice/full/prices.csv).  (b) Schematic of Proposition 2.
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

p = pd.read_csv(DATA / "E11T/reprice/full/prices.csv")
p = p[(p.method == "DPC") & (p.official_harmful == True) & (p.status == "complete")]
nat = p[(p.gain_source == "natural_gain") & (p.model == "native")]
cor = p[(p.gain_source == "redesigned_gain") & (p.model == "corrected")]
def shares(g):
    D = g.D.values
    return g.finite_raw_A.values / D, (g.finite_raw_Bx + g.finite_raw_Bw).values / D
fig = plt.figure(figsize=(2.55, 2.25))
ax = fig.add_axes([0.2, 0.17, 0.77, 0.75])
LO, HI = -0.6, 1.6
ax.add_patch(Polygon([[0.5, LO], [HI, LO], [HI, HI], [0.5, 0.5]], closed=True, color=SUR, alpha=0.07, lw=0))
ax.add_patch(Polygon([[LO, 0.5], [0.5, 0.5], [HI, HI], [LO, HI]], closed=True, color=DEB, alpha=0.07, lw=0))
for g, c, lab in ((nat, SUR, "natural design, natural surrogate"), (cor, DEB, r"redesign, debiased surrogate")):
    a, b = shares(g)
    ax.scatter(np.clip(a, LO + .02, HI - .02), np.clip(b, LO + .02, HI - .02), s=6 if c == SUR else 14,
               color=c, lw=0, alpha=0.6 if c == SUR else 0.9, zorder=3, marker="o" if c == SUR else "D")
ax.plot([LO, HI], [LO, HI], color="#a0a0a0", lw=0.5, ls=":")
ax.axvline(0, color="#d4d4d4", lw=0.5); ax.axhline(0, color="#d4d4d4", lw=0.5)
ax.set_xlim(LO, HI); ax.set_ylim(LO, HI)
ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
ax.set_xlabel("share carried by the response term", labelpad=1.5)
ax.set_ylabel("share carried by the anchor term", labelpad=1.5)

ax.text(-0.55, -0.55, "natural designs:\nresponse-dominated\n351/356", fontsize=6.2, color=SUR, ha="left", va="bottom", fontweight="bold")
ax.text(-0.55, 1.55, "redesigns on $\\tilde F$:\nanchor-dominated 12/13", fontsize=6.2, color=DEB, ha="left", va="top", fontweight="bold")

fig.savefig(OUT / "theory_a.pdf"); fig.savefig(OUT / "png" / "theory_a.png", dpi=300)
fig = plt.figure(figsize=(3.2, 2.0))
ax = fig.add_axes([0.08, 0.13, 0.9, 0.8])
d = np.linspace(-0.45, 1.0, 200)
band = 0.16
ax.axvspan(-band, band, color=LOG, alpha=0.22, lw=0)
s1 = d.copy()
with np.errstate(invalid="ignore"):
    # The fractional power is unused below the band.
    s2 = np.where(d <= band, d, band - 1.6 * (d - band) ** 1.3 + 0.35 * (d - band))
ax.plot(d, s1, color=TRUE, lw=1.3)
ax.plot(d, s2, color=TRUE, lw=1.3, ls=(0, (4, 1.8)))
xl = np.random.default_rng(1).uniform(-band, band, 16)
ax.scatter(xl, xl + np.random.default_rng(2).normal(0, 0.01, 16), s=4, color="#707070", lw=0, zorder=4)
ax.axvline(0.8, color=QUERY, lw=0.7, ls=(0, (2, 1.5)))
ax.text(0.78, 0.98, "query", fontsize=6.2, color=QUERY, ha="right", va="top")
ax.text(0.0, -0.6, "logs", fontsize=6.2, color="#707070", ha="center", va="bottom")
ax.text(0.98, 0.62, "system 1:\ncontroller safe", fontsize=6.2, color=TRUE, ha="right", va="top")
ax.text(0.42, -0.24, "system 2:\ncontroller harmful", fontsize=6.2, color=TRUE, ha="center", va="top")
ax.text(-0.42, 0.86, "identical logs,\nidentical surrogate", fontsize=6.2, color="#4d4d4d", ha="left", va="top")
ax.set_xlim(-0.45, 1.0); ax.set_ylim(-0.62, 1.0); ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r"action deviation $\delta$", labelpad=2); ax.set_ylabel(r"true response to $\delta$", labelpad=1.5)

fig.savefig(OUT / "theory_b.pdf"); fig.savefig(OUT / "png" / "theory_b.png", dpi=300)
a, b = shares(nat); print("nat", len(a), np.median(a), np.median(b)); a, b = shares(cor); print("cor", len(a), np.median(a), np.median(b))
