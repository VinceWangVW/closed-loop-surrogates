"""Figure 4 (mitigation), fresh-seed cohort.
(a,b) natural vs. corrected design, normalized loss per surrogate (E11 paired_redesign_units.csv).
(c) harm vs. improvement of deployment rules on excited logs (figures_data/rule_risk_and_loss.csv).
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
sys.path.insert(0, str(ROOT))
from paper.practice import practice_label
import pandas as pd, numpy as np
import matplotlib.pyplot as plt

r = pd.read_csv(DATA / "E11/paired_redesign_units.csv")
fig = plt.figure(figsize=(5.5, 1.52))
gs = fig.add_gridspec(1, 3, left=0.088, right=0.985, top=0.88, bottom=0.2, wspace=0.42, width_ratios=[1, 1, 1.25])
FL = 1e-3
def fl(v): return np.clip(v, FL, 2.0)
for k, meth in enumerate(["LR", "DPC"]):
    ax = fig.add_subplot(gs[0, k])
    g = r[r.method == meth]
    ax.fill_between([FL, 2.2], [FL, 2.2], [FL, FL], color=DEB, alpha=0.06, lw=0, zorder=0)
    for p in ["P1", "P2", "P3", "P4"]:
        gg = g[g.platform == p]
        ax.scatter(fl(gg.old_loss__truth), fl(gg.new_loss__truth), s=4, color=PLAT[p], lw=0, alpha=0.6, zorder=2, label=p)
    nh = g[g.newly_harmful__truth]
    ax.scatter(fl(nh.old_loss__truth), fl(nh.new_loss__truth), s=14, facecolor="none", edgecolor=HARM, lw=0.7, zorder=3)
    ax.plot([FL, 2.2], [FL, 2.2], color=TRUE, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(FL * 0.8, 2.6); ax.set_ylim(FL * 0.8, 2.6)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1], [r"$\leq\!10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1], [r"$\leq\!10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"]); ax.minorticks_off()
    ax.set_xlabel(r"natural design $\ell^\ast$", labelpad=1.5)
    if k == 0: ax.set_ylabel(r"redesign on $\tilde F$, $\ell^\ast$", labelpad=1.5)
    imp = int((g.gap__truth > 0).sum()); n = len(g)
    ax.set_title(f"$\\bf{{{'a' if k == 0 else 'b'}}}$  {meth}")
    ax.text(1.6, 1.4e-3, f"improved\n{imp}/{n}", fontsize=6.2, color=DEB, ha="right", va="bottom", fontweight="bold")
    ax.text(1.3e-3, 1.4, f"new harm: {int(g.newly_harmful__truth.sum())}", fontsize=6.0, color=HARM, ha="left", va="top")
    if k == 1:
        h = [plt.Line2D([0], [0], marker="o", ls="", color=PLAT[p], ms=3) for p in PLAT]
        ax.legend(h, list(PLAT), loc="upper left", bbox_to_anchor=(0.0, 0.88), handletextpad=0.1, labelspacing=0.15, fontsize=5.9)

# (c) harm vs improvement
ax = fig.add_subplot(gs[0, 2])
rr = pd.read_csv(DATA / "E11_1D_analysis/figures_data/rule_risk_and_loss.csv")
rr = rr[(rr.scope == "ALL") & (rr.sigma == "positive")].set_index("rule")
pts = [("always_old", "keep incumbent", "#a0a0a0", "o"), ("always_LR", "always LR", "#a0a0a0", "o"),
       ("always_DPC", "always DPC", "#a0a0a0", "o"), ("practical_protection", practice_label(short=True), "#707070", "s"),
       ("D0_LR", "original-readout gate", "#707070", "s"), ("rho_LR", r"gate $\rho$", SUR, "s"),
       ("unchecked_corrected_LR", "corrected LR, no checks", "#7FBFAE", "D"), ("debiased_DPC", "corrected DPC", "#7FBFAE", "D"),
       ("debiased_LR", "our rule", DEB, "*")]
f = lambda x: np.sqrt(x)
ax.axvspan(-0.3, f(6), color=DEB, alpha=0.07, lw=0)
for key, lab, c, mk in pts:
    x = rr.loc[key, "harmful_clusters__truth"]; y = 100 * rr.loc[key, "fraction_of_improvement_to_reference__truth"]
    x = f(x)
    ax.scatter(x, y, s=34 if mk == "*" else 14, color=c, marker=mk, zorder=3, lw=0)
    pos = {"D0_LR": (f(28), 64, "center"), "always_LR": (f(132), 58, "right"), "practical_protection": (f(28), 20, "center")}
    if key in pos:
        tx, ty, ha = pos[key]
        ax.annotate(lab, (x, y), xytext=(tx, ty), textcoords="data", fontsize=5.9, ha=ha, va="center", color="#3a3a3a",
                    arrowprops=dict(arrowstyle="-", color="#a0a0a0", lw=0.5, shrinkA=1, shrinkB=2))
        continue
    off = {"always_old": (3, 3, "left"), "always_DPC": (-3, -8, "right"), "rho_LR": (4, -2, "left"),
           "unchecked_corrected_LR": (4, 2, "left"), "debiased_DPC": (4, -6, "left"), "debiased_LR": (5, -3, "left")}[key]
    ax.annotate(lab, (x, y), xytext=(off[0], off[1]), textcoords="offset points", fontsize=5.9, ha=off[2], va="center",
                color=DEB if key == "debiased_LR" else "#3a3a3a", fontweight="bold" if key == "debiased_LR" else "normal")
ax.set_xlim(-0.4, f(135)); ax.set_xticks([f(v) for v in [0, 1, 10, 50, 100]], ["0", "1", "10", "50", "100"]); ax.set_ylim(-6, 100)
excited_clusters = int(rr.loc["always_old", "positive_sigma_clusters"])
ax.set_xlabel(f"harmful clusters (of {excited_clusters})", labelpad=1.5); ax.set_ylabel("improvement attained (%)", labelpad=1.5)
ax.set_title("$\\bf{c}$  Harm vs. improvement")
fig.savefig(OUT / "mitigation.pdf"); fig.savefig(OUT / "png" / "mitigation.png", dpi=300)
