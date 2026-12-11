"""Figures for the paper, drawn from the JSON files in ../output."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "output"

g = json.loads((OUT / "general.json").read_text())
b = g["basins"]
lab = [f"n={r['n']},d={r['d']}\n#{r['trial']}" for r in b]
x = np.arange(len(b))
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.bar(x - 0.27, [r["complex_solved"] for r in b], 0.27, label="complex variables: reached a solution", color="#2a6fb0")
ax.bar(x, [r["real_solved"] for r in b], 0.27, label="real variables: reached a solution", color="#e39b2d")
ax.bar(x + 0.27, [r["real_stuck_at_false_min"] for r in b], 0.27, label="real variables: stopped at a spurious minimum", color="#b23a3a")
ax.set_xticks(x)
ax.set_xticklabels(lab, fontsize=7)
ax.set_ylabel("runs (of 40)")
ax.set_ylim(0, 44)
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
fig.tight_layout()
fig.savefig(HERE / "fig_complex_vs_real.pdf")

gh = g["ghosts"]
fig, ax = plt.subplots(figsize=(4.6, 3.4))
gam = np.array([r["gamma"] for r in gh])
mn = np.array([-r["min_eig"] for r in gh])
ax.loglog(gam, mn, "o", ms=3, alpha=0.6, color="#2a6fb0")
lim = [min(gam.min(), mn.min()) / 1.5, max(gam.max(), mn.max()) * 1.5]
ax.loglog(lim, lim, "k--", lw=1)
ax.set_xlabel(r"$|Q_f(v)|$, $v$ a unit vector in $\ker J$")
ax.set_ylabel(r"$-\lambda_{\min}$ of the Hessian")
ax.set_title(f"{len(gh)} spurious equilibria of random systems", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_ghost_hessian.pdf")
print("ok")
