"""Figure of the follow-up checks (see docs/PILOT_LOG.md, "Third night"). Run from the repository root after
scripts/pilot_followup.py has written results/summaries/pilot_teacher_followup.json.

Writes results/figures/pilot_followup.png: (a) D1, similarity of final networks against the SSWM mutation size;
(b) D2, advantage of the dense wiring against the size of the correlated groups; (c) D3, extra gain of the sparse wiring
from evolvable noise against the signal correlation.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, VIOLET, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#1f1f1e", "#6b6a64", "#e4e3dd"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150})
F = json.load(open("results/summaries/pilot_teacher_followup.json"))
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), constrained_layout=True)

# (a) D1: weight correlation against mutation size, one line per (teacher, K) for each kind of pair
ax = axes[0]
sets = sorted({(r["seed"], r["K"]) for r in F["mutation"] if "sigma_m" in r})
for seed, K in sets:
    rows = sorted((r for r in F["mutation"] if r.get("sigma_m") and (r["seed"], r["K"]) == (seed, K)), key=lambda r: r["sigma_m"])
    main = (seed, K) == (100, 24)  # the set with the most mutation sizes is drawn bold, the others faint
    style = dict(lw=2 if main else 1, alpha=1 if main else 0.55, ms=6 if main else 4, mec="white", mew=1 if main else 0.5)
    for key, color, marker, label in (("same", VIOLET, "o", "two SSWM runs, same start"), ("between", INK, "s", "SSWM and gradient descent, same start")):
        v = [(r["sigma_m"], np.mean(r[key])) for r in rows if r[key]]
        ax.plot(*zip(*v), color=color, marker=marker if K == 24 else "^", label=label if main else None, ls="-" if K == 24 else "--", **style)
gd_diff = np.mean([np.mean(r["gd_diff"]) for r in F["mutation"] if "gd_diff" in r])
ax.axhline(1.0, color=AQUA, lw=1.5, label="two gradient descent runs, same start")
ax.axhline(gd_diff, color=AQUA, lw=1.5, ls=":", label="two gradient descent runs, different starts")
ax.set_xscale("log"); ax.set_xticks([0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1]); ax.set_xticklabels(["0.003", "0.006", "0.0125", "0.025", "0.05", "0.1"]); ax.minorticks_off()
ax.set_xlabel("SSWM mutation size (standard deviation of one mutation)"); ax.set_ylabel("weight correlation of two final networks")
ax.set_ylim(0.25, 1.02); ax.set_title("D1: smaller mutations, more reproducible SSWM")
ax.legend(loc="lower left", fontsize=7.5, title="solid: 24 environments (3 teachers); dashed: 96", title_fontsize=7.5)

# (b) D2: dense - sparse against group size, simulated and from the references
ax = axes[1]
G = F["groups"]
sizes = [2, 5, 10]
seeds = sorted({r["seed"] for r in G if r["group"] != 5})
for key, color, marker, label in ((lambda r: r["dense"] - r["sparse"], ORANGE, "s", "trained students"), (lambda r: r["pool"] - r["shrink"], MUTED, "D", "references from the teacher alone")):
    vals = [[key(r) for r in G if r["group"] == g and r["seed"] in seeds] for g in sizes]
    for g, v in zip(sizes, vals): ax.plot([g] * len(v), v, marker, color=color, alpha=0.3, ms=4, mew=0)
    ax.plot(sizes, [np.mean(v) for v in vals], color=color, marker=marker, lw=2, ms=6, mec="white", mew=1, label=label, ls="-" if color == ORANGE else "--")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(sizes); ax.set_xlabel("signals per correlated group"); ax.set_ylabel("log F, dense wiring minus sparse wiring")
ax.set_title("D2: more signals to pool, larger dense advantage"); ax.legend(loc="upper left", fontsize=8)

# (c) D3: sparse gain - dense gain against the correlation, simulated and predicted
ax = axes[2]
R = F["d3c"]
cs = sorted({r["c"] for r in R})
for key, color, marker, label in ((lambda r: r["gain_sparse"] - r["gain_dense"], BLUE, "o", "simulated"), (lambda r: r["pred_sparse"] - r["pred_dense"], MUTED, "D", "bet-hedging prediction, teacher alone")):
    vals = [[key(r) for r in R if r["c"] == c] for c in cs]
    for c, v in zip(cs, vals): ax.plot([c] * len(v), v, marker, color=color, alpha=0.3, ms=4, mew=0)
    ax.plot(cs, [np.mean(v) for v in vals], color=color, marker=marker, lw=2, ms=6, mec="white", mew=1, label=label, ls="-" if color == BLUE else "--")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(cs); ax.set_xlabel("correlation of signals within a group, c"); ax.set_ylabel("gain from noise, sparse minus dense (log F)")
ax.set_title("D3: sparse gains more from noise as c grows"); ax.legend(loc="upper left", fontsize=8)
fig.savefig("results/figures/pilot_followup.png")
print("wrote results/figures/pilot_followup.png")
