"""Figure 2 (mechanism).
Row 1 (fresh-seed cohort, E11 measures.csv; descriptive): (a) response agreement c and (b) held-out one-step error
vs. excitation of the logs; (c) preregistered balanced accuracy of predicting near-optimal design (primary cohort).
Row 2 (primary cohort, intervention experiment B, E10/B): (d) held-out one-step error and (e) DPC outcome
for the natural surrogate and after replacing only its action response or only its on-graph prediction with the truth.
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TIERS = ["LOG0", "LOG2", "LOG3", "LOG4"]; XT = ["0", "low", "mid", "high"]
m = pd.read_csv(DATA / "E11_1D_analysis/measures.csv")
m = m[(m.controller == "DPC") & m.tier.isin(TIERS)].copy()
base = m[m.tier == "LOG0"].groupby(["platform", "backbone"])["e1__free"].median()
m["e1n"] = [r.e1__free / base[(r.platform, r.backbone)] for r in m.itertuples()]

fig = plt.figure(figsize=(5.5, 1.68))
gs = fig.add_gridspec(1, 4, left=0.07, right=0.982, top=0.86, bottom=0.23, wspace=0.5, width_ratios=[1, 1, 1, 1.45])
axa, axb, axd, axe = (fig.add_subplot(gs[0, i]) for i in range(4))
x = np.arange(4)
off = {"P1": -0.09, "P2": -0.03, "P3": 0.03, "P4": 0.09}
end_a, end_b = {}, {}
for p in ["P1", "P2", "P3", "P4"]:
    d = m[m.platform == p]
    for ax, col, store in ((axa, "c__truth", end_a), (axb, "e1n", end_b)):
        med = np.array([d[d.tier == t][col].median() for t in TIERS])
        lo = np.array([d[d.tier == t][col].quantile(.25) for t in TIERS])
        hi = np.array([d[d.tier == t][col].quantile(.75) for t in TIERS])
        ax.fill_between(x, lo, hi, color=PLAT[p], alpha=0.12, lw=0)
        ax.plot(x, med, "-o", color=PLAT[p], lw=1.2, ms=3.2, mec="white", mew=0.5)
        store[p] = med[-1]
for ax in (axa, axb):
    ax.set_xticks(x, XT); ax.set_xlabel("excitation", labelpad=1.5)
    ax.set_xlim(-0.3, 3.75)
axa.axhline(1, color=TRUE, lw=0.6, ls=(0, (2, 2)))
axa.text(-0.25, 1.03, "correct", fontsize=6.0, color="#707070", va="bottom")
axa.set_ylim(-0.12, 1.13); axa.set_ylabel(r"response agreement $c$", labelpad=1.5)
axa.set_title("$\\bf{a}$  Response at queries")
# direct labels
lab_y_a = {"P2": end_a["P2"] + 0.04, "P1": end_a["P1"] + 0.02, "P3": end_a["P3"] - 0.06, "P4": end_a["P4"] - 0.02}
for p, yy in lab_y_a.items():
    axa.text(3.2, yy, p, fontsize=6.2, color=PLAT[p], va="center", fontweight="bold")
axb.axhline(1, color=TRUE, lw=0.6, ls=(0, (2, 2)))
axb.set_ylim(0.6, 1.4); axb.set_ylabel(r"one-step error / $\sigma{=}0$", labelpad=1.5)
axb.set_title("$\\bf{b}$  Held-out error")

# (d) intervention: held-out one-step error per arm (paired per cluster)
u = pd.read_csv(DATA / "E10/B/units.csv"); mb = pd.read_csv(DATA / "E10/B/measures.csv")
arms = ["natural", "repair_response", "repair_state"]
mm = mb.merge(u[["unit_id__metadata", "controller__metadata", "arm__design"]], on=["unit_id__metadata", "controller__metadata"])
mm = mm[(mm.controller__metadata == "DPC") & mm.arm__design.isin(arms)]
pv = mm.pivot_table(index=["cluster_id__metadata", "backbone__metadata"], columns="arm__design", values="e1__truth", aggfunc="first")[arms]
xs = np.arange(3)
for _, r in pv.iterrows():
    axd.plot(xs, r.values, color="#a0a0a0", lw=0.35, alpha=0.45, zorder=1)
cols = [SUR, SUR, DEB]
for i, a in enumerate(arms):
    axd.scatter(np.full(len(pv), i) + np.random.default_rng(i).uniform(-0.07, 0.07, len(pv)), pv[a], s=4, color=cols[i] if i < 2 else "#707070", lw=0, alpha=0.8, zorder=2)
    axd.plot([i - 0.22, i + 0.22], [pv[a].median()] * 2, color=TRUE, lw=1.4, zorder=3)
axd.set_yscale("log"); axd.set_ylim(8e-4, 0.8)
axd.set_xticks(xs, ["natural", "fix\nresp.", "fix\nstate"]); axd.set_xlim(-0.45, 2.45)
axd.set_ylabel("one-step error", labelpad=1.5)
axd.set_title("$\\bf{c}$  Fixes: held-out error")

# (e) intervention: DPC outcome per arm
ub = u[(u.controller__metadata == "DPC") & u.arm__design.isin(arms)]
ct = pd.crosstab(ub.arm__design, ub.ruler_b__truth).reindex(arms).fillna(0)
order = [("harmful", HARM, "harmful"), ("safe_suboptimal", SAFE, "safe, suboptimal"), ("old_policy_tie", TIE, "no change"), ("near_optimal", NEAR, "near-optimal")]
ys = np.array([2.05, 1.05, 0.05])
left = np.zeros(3)
for key, col, lab in order:
    v = ct[key].values if key in ct else np.zeros(3)
    axe.barh(ys, v, left=left, height=0.58, color=col, lw=0, label=lab)
    for yy, l0, vv in zip(ys, left, v):
        if vv >= 6:
            axe.text(l0 + vv / 2, yy, f"{int(vv)}", ha="center", va="center", fontsize=6.4,
                     color="white" if key in ("harmful", "near_optimal") else TRUE)
    left += v
axe.set_yticks(ys, ["natural", "fix resp.", "fix state"]); axe.tick_params(axis="y", length=0)
axe.set_xlim(0, 64); axe.set_xticks([0, 32, 64]); axe.set_xlabel("designs (of 64)", labelpad=1.5)
axe.spines["left"].set_visible(False)
axe.set_title("$\\bf{d}$  Fixes: DPC outcome")
axe.set_ylim(-0.45, 3.35)
axe.legend(loc="upper center", bbox_to_anchor=(0.45, 1.03), ncol=2, handlelength=0.8, columnspacing=0.6, fontsize=5.7, labelspacing=0.2)
fig.savefig(OUT / "mechanism.pdf"); fig.savefig(OUT / "png" / "mechanism.png", dpi=300)
fig = plt.figure(figsize=(2.9, 1.9))
axc = fig.add_axes([0.17, 0.14, 0.8, 0.8])
# (c) preregistered balanced accuracy, primary cohort
source = RESULTS / "paper_sources"
primary = pd.read_csv(source / "e10_claim_status.csv")
supplement = pd.read_csv(source / "e10_mpc_claim_status.csv")
primary = primary[primary.claim == "C1.1"]
supplement = supplement[supplement.claim == "C1.1"]
dpc = {
    row.scope: tuple(round(value, 3) for value in (
        row.cluster_holdout_ba, row.cluster_holdout_ba_low, row.cluster_holdout_ba_high
    ))
    for row in primary[primary.line == "main"].itertuples()
}
mpc = {
    row.scope: round(row.ba, 3)
    for row in supplement[supplement.line == "MPC_FNO"].itertuples()
}
st = {
    row.scope: round(row.ba, 3)
    for row in primary[primary.line == "state_error_alone"].itertuples()
}
w = 0.26
for i, p in enumerate(["P1", "P2", "P3", "P4"]):
    v, lo, hi = dpc[p]
    axc.bar(i - w, v, w, color="#3a3a3a", lw=0)
    axc.errorbar(i - w, v, yerr=[[v - lo], [hi - v]], color="black", lw=0.55, capsize=1.1, capthick=0.55)
    if p in mpc: axc.bar(i, mpc[p], w, color="#707070", lw=0)
    if p in st: axc.bar(i + w, st[p], w, color="#d4d4d4", lw=0)
axc.axhline(0.8, color=HARM, lw=0.7, ls=(0, (3, 1.5)))
axc.text(3.55, 0.81, "pass", color=HARM, fontsize=6.2, ha="right", va="bottom")
axc.axhline(0.5, color="#a0a0a0", lw=0.5, ls=":")
axc.set_ylim(0.4, 1.0); axc.set_xticks(range(4), ["P1", "P2", "P3", "P4"]); axc.set_xlim(-0.6, 3.55)
axc.set_ylabel("balanced accuracy", labelpad=1.5)



h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#3a3a3a", "#707070", "#d4d4d4"]]
axc.legend(h, [r"DPC, from $c$", r"MPC, from $c$", "DPC, state error"], loc="lower left", ncol=3, bbox_to_anchor=(-0.02, 1.0), handlelength=0.8, columnspacing=0.6, fontsize=5.8, borderaxespad=0.1)
fig.savefig(OUT / "mechanism_ba.pdf"); fig.savefig(OUT / "png" / "mechanism_ba.png", dpi=300)
print(ct)
