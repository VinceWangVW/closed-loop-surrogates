"""Figure 3 (prediction), fresh-seed cohort, excited logs.
(a,b) DPC designs: predicted cost ratio vs. true cost ratio, by off-policy evaluation on the natural surrogate (a)
and by the gate's rho on the debiased surrogate (b); E11 units.csv + measures.csv.
(c,d) harmful controllers admitted at the gate's number of deployments (cross_tier_matching.csv, preregistered).
(e) kappa balanced accuracy (kappa_by_platform.csv, preregistered).
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

u = pd.read_csv(DATA / "E11/units.csv"); m = pd.read_csv(DATA / "E11_1D_analysis/measures.csv")
d = u.merge(m, on=["unit_id", "controller", "platform", "backbone", "tier", "sigma", "cluster_id"])
d = d[(d.controller == "DPC") & (d.sigma > 0)].copy()
d["ratio"] = d.j__truth / d.j_old__truth

fig = plt.figure(figsize=(5.5, 1.75))
gs = fig.add_gridspec(1, 2, left=0.075, right=0.6, top=0.88, bottom=0.2, wspace=0.3)
axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
LO, HI = 0.4, 6.0
def clip(v): return np.clip(v, LO * 1.02, HI * 0.97)
rng = np.random.default_rng(0)
for ax, col, title, name in ((axa, "ope_design__free", "$\\bf{a}$  OPE, natural surrogate", "predicted ratio (OPE)"),
                             (axb, "rho__free", r"$\bf{b}$  Gate $\rho$, debiased surrogate", r"predicted ratio $\rho$")):
    ax.add_patch(Rectangle((LO, LO), 1 - LO, HI - LO, color=DEB, alpha=0.07, lw=0, zorder=0))
    ax.add_patch(Rectangle((LO, 1.01), HI - LO, HI - 1.01, color=HARM, alpha=0.05, lw=0, zorder=0))
    xv = clip(d[col].values); yv = clip(d.ratio.values)
    jit = np.exp(rng.normal(0, 0.012, len(xv)))
    h = d.harmful__truth.values
    ax.scatter(xv[~h] * jit[~h], yv[~h], s=4, color="#8c8c8c", lw=0, alpha=0.55, zorder=2)
    ax.scatter(xv[h] * jit[h], yv[h], s=5, color=HARM, lw=0, alpha=0.75, zorder=3)
    ax.axvline(1, color=TRUE, lw=0.7, ls=(0, (3, 1.5)), zorder=4)
    ax.axhline(1.01, color=TRUE, lw=0.5, ls=":", zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LO, HI); ax.set_ylim(LO, HI)
    ticks = [0.5, 1, 2, 5]
    ax.set_xticks(ticks, ["0.5", "1", "2", r"$\geq$5"]); ax.set_yticks(ticks, ["0.5", "1", "2", r"$\geq$5"])
    ax.minorticks_off()
    ax.set_xlabel(name, labelpad=1.5); ax.set_title(title)
    nh = int(((d[col] < 1) & d.harmful__truth).sum()); ns = int(((d[col] < 1) & ~d.harmful__truth).sum())
    harmful_total = int(d.harmful__truth.sum())
    safe_total = len(d) - harmful_total
    bx = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9)
    if col == "ope_design__free":
        ax.text(5.5, 4.6, f"harmful admitted: {nh}/{harmful_total}", fontsize=6.4, color=HARM, ha="right", va="top", fontweight="bold", bbox=bx, zorder=6)
        ax.text(5.5, 0.47, f"safe admitted: {ns}/{safe_total}", fontsize=6.4, color=DEB, ha="right", va="bottom", fontweight="bold", bbox=bx, zorder=6)
    else:
        ax.text(0.43, 4.6, f"harmful admitted: {nh}/{harmful_total}", fontsize=6.4, color=HARM, ha="left", va="top", fontweight="bold", bbox=bx, zorder=6)
        ax.text(5.5, 0.47, f"safe admitted: {ns}/{safe_total}", fontsize=6.4, color=DEB, ha="right", va="bottom", fontweight="bold", bbox=bx, zorder=6)

axa.set_ylabel("true cost ratio $J/J_{\\mathrm{old}}$", labelpad=1.5)

# (c) matched deployments, LR and DPC in one panel
cm = pd.read_csv(DATA / "E11_1D_analysis/figures_data/cross_tier_matching.csv")
cm = cm[(cm.scope == "ALL") & (cm.variant.isin(["main", "sigma"]))]
LAB = {"e1": "one-step error", "e10": "ten-step error", "ens_log": "ensemble, logs", "ens_rollout": "ensemble, rollout",
       "ope_design": "OPE, design model", "ope_cross": "OPE, across members", "lstd": "FQE, quadratic",
       "nn_fqe": "FQE, neural$^{\\dagger}$", "action_deviation": "action deviation", "PE": "excitation index", "sigma": "rank by $\\sigma$"}
ORDER = ["sigma"] + list(cm[(cm.method == "LR") & (cm.variant == "main")].sort_values("comparator_expected_harmful__truth")["reading"])
axc = fig.add_axes([0.775, 0.2, 0.215, 0.68])
ys = np.arange(len(ORDER) + 1)
rho_counts = {}
for k, (meth, col, off) in enumerate([("LR", "#5a5a5a", 0.2), ("DPC", "#b5b5b5", -0.2)]):
    dd = cm[cm.method == meth].set_index("reading")
    rho = int(dd["rho_harmful__truth"].iloc[0])
    rho_counts[meth] = rho
    vals = [dd.loc[r, "comparator_expected_harmful__truth"] for r in ORDER] + [rho]
    cols = [col] * len(ORDER) + [DEB]
    axc.barh(ys + off, vals, height=0.38, color=cols, lw=0, label=meth)
axc.set_yticks(ys, [LAB[r] for r in ORDER] + [r"gate $\rho$"], fontsize=5.9)
axc.get_yticklabels()[-1].set_color(DEB); axc.get_yticklabels()[-1].set_fontweight("bold")
axc.tick_params(axis="y", length=0); axc.spines["left"].set_visible(False)
axc.set_xlim(0, 140); axc.set_xticks([0, 50, 100]); axc.set_xlabel("harmful admitted", labelpad=1.5)
axc.set_title("$\\bf{c}$  Matched deployments", x=-0.3)
axc.text(6, ys[-1], f"LR {rho_counts['LR']}, DPC {rho_counts['DPC']}", va="center", fontsize=5.9, color=DEB, fontweight="bold")
axc.legend(loc="lower right", fontsize=5.9, handlelength=0.9, borderaxespad=0.2)
fig.savefig(OUT / "prediction.pdf"); fig.savefig(OUT / "png" / "prediction.png", dpi=300)
fig = plt.figure(figsize=(2.4, 1.7))
axe = fig.add_axes([0.2, 0.15, 0.76, 0.8])
kk = pd.read_csv(DATA / "E11_1D_analysis/figures_data/kappa_by_platform.csv"); kk = kk[kk.sigma == "positive"].set_index("platform")
PL = ["P1", "P2", "P3", "P4"]; v = kk.loc[PL, "balanced_accuracy__truth"].values
lo = v - kk.loc[PL, "low95__truth"].values; hi = kk.loc[PL, "high95__truth"].values - v
cols = [DEB if st == "预注册检验通过" else "#d4d4d4" for st in kk.loc[PL, "status__truth"]]
axe.bar(range(4), v, 0.56, color=cols, lw=0)
axe.errorbar(range(4), v, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.55, capsize=1.1, capthick=0.55)
axe.axhline(0.8, color=HARM, lw=0.7, ls=(0, (3, 1.5)))
axe.set_ylim(0.5, 1.0); axe.set_xticks(range(4), PL); axe.set_xlim(-0.55, 3.55)
axe.set_ylabel("balanced accuracy", labelpad=1.5)
fig.savefig(OUT / "kappa_ba.pdf"); fig.savefig(OUT / "png" / "kappa_ba.png", dpi=300)
