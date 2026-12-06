"""Appendix figure: P2 (cubic reaction-diffusion) fields from the exported E11 trajectories (e11_pde_visualization/P2.npz).
Top: logged trajectories with routine logs (sigma=0) and the highest excitation (sigma=.081), and their action deviations.
Bottom: true closed loop from one common initial state under the incumbent, natural DPC, and the rule's corrected LR."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
d = np.load(DATA / "pde" / "P2.npz", allow_pickle=False)
x = d["x"]
fig = plt.figure(figsize=(5.5, 3.5))
top = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.93, bottom=0.6, wspace=0.38, width_ratios=[1, 1, 1.15])
bot = fig.add_gridspec(1, 4, left=0.08, right=0.985, top=0.43, bottom=0.18, wspace=0.38, width_ratios=[1, 1, 1, 1.15])
cm = "RdBu_r"
def field(ax, q, t, title, vmax):
    im = ax.imshow(q.T, origin="lower", aspect="auto", extent=[t[0], t[-1], x[0], x[-1]], cmap=cm, norm=SymLogNorm(linthresh=1e-3, vmin=-vmax, vmax=vmax), interpolation="nearest")
    ax.set_title(title); ax.set_xlabel("time", labelpad=1.5); ax.grid(False)
    return im
vL = float(max(np.abs(d["log0_q"]).max(), np.abs(d["log4_q"]).max()))
a0 = fig.add_subplot(top[0, 0]); field(a0, d["log0_q"], d["log_t"], r"$\bf{a}$  Routine log, $\sigma=0$", vL); a0.set_ylabel("space $x$", labelpad=1.5)
a1 = fig.add_subplot(top[0, 1]); im = field(a1, d["log4_q"], d["log_t"], r"$\bf{b}$  Excited log, $\sigma=.081$", vL)
a2 = fig.add_subplot(top[0, 2])
tt = d["log_t_action"]
cols = ["#332288", "#DDAA33", "#AA3377"]
for j in range(3):
    a2.plot(tt, d["log4_delta"][:, j], color=cols[j], lw=0.8, label=f"actuator {j+1}")
a2.plot(tt, d["log0_delta"][:, 0], color="#1a1a1a", lw=1.2, ls=(0, (3, 1.5)), label=r"$\sigma=0$ (all)")
a2.set_title(r"$\bf{c}$  Action deviation $\delta$"); a2.set_xlabel("time", labelpad=1.5)
a2.set_ylim(-6, 7.5)
a2.legend(fontsize=5.4, ncol=2, loc="upper center", handlelength=1.0, columnspacing=0.6, borderaxespad=0.1, labelspacing=0.15)
T = 40
vC = float(np.abs(d["old_q"][:T + 1]).max())
for k, (key, name) in enumerate([("old", "Incumbent"), ("natural_dpc", "Natural DPC"), ("rule", "Our rule (corr. LR)")]):
    ax = fig.add_subplot(bot[0, k])
    field(ax, d[f"{key}_q"][:T + 1], d["t"][:T + 1], r"$\bf{" + "def"[k] + "}$  " + name, vC)
    if k == 0: ax.set_ylabel("space $x$", labelpad=1.5)
ax = fig.add_subplot(bot[0, 3])
for key, name, c in [("old", "incumbent", "#1a1a1a"), ("natural_dpc", "natural DPC", SUR), ("rule", "our rule", DEB)]:
    ax.plot(d["t_stage"][:T], d[f"{key}_stage_cost"][:T], color=c, lw=1.0, label=name)
ax.set_yscale("log"); ax.set_title(r"$\bf{g}$  Stage cost"); ax.set_xlabel("time", labelpad=1.5)
ax.legend(fontsize=5.6, loc="upper right", handlelength=1.2, borderaxespad=0.1)
cax = fig.add_axes([0.08, 0.055, 0.3, 0.018])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=5.5, length=1.5); cb.set_ticks([-1, -1e-2, 0, 1e-2, 1]); cb.ax.set_xticklabels(["$-1$", "$-10^{-2}$", "0", "$10^{-2}$", "1"])
fig.text(0.40, 0.055, "field $q(x,t)$, symmetric log scale", fontsize=5.8, va="bottom")
fig.savefig(OUT / "pde_p2.pdf"); fig.savefig(OUT / "png" / "pde_p2.png", dpi=300)
print(d["J"], d["J_old"], d["J_initial"])
