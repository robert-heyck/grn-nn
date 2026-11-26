"""Figures of the teacher-design pilots (see docs/PILOT_LOG.md). Run from the repository root, after
scripts/pilot_grid_summary.py, scripts/pilot_theory.py and scripts/pilot_d1_pairs.py have written their summaries.

Writes results/figures/pilot_d1.png, pilot_d2.png, pilot_d3.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUM = "results/summaries/"
BLUE, ORANGE, AQUA, VIOLET, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#1f1f1e", "#6b6a64", "#e4e3dd"
WIRING = {"sparse": (BLUE, "o"), "dense": (ORANGE, "s")}  # color and marker of each wiring, the same in every panel
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150})
theory = json.load(open(SUM + "pilot_teacher_theory.json"))["rows"]
grid = json.load(open(SUM + "pilot_teacher_d23_grid_summary.json"))


def mean_line(ax, x, groups, color, marker, label, ls="-"):
    """Per-seed values as faint points and their mean as a line. groups: one list of values per x."""
    for xi, v in zip(x, groups):
        ax.plot([xi] * len(v), v, marker, color=color, alpha=0.3, ms=4, mew=0)
    ax.plot(x, [np.mean(v) for v in groups], ls, color=color, marker=marker, ms=6, lw=2, label=label, mec="white", mew=1)


def fig_d2():
    """D2: fitness of sparse and dense students without noise, against sensing noise and signal correlation."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, c in zip(axes[:2], (0.0, 0.7)):
        rows = sorted((r for r in grid["d2"] if r["c"] == c), key=lambda r: r["alpha"])
        x = [r["alpha"] for r in rows]
        for w in ("sparse", "dense"):
            mean_line(ax, x, [r[w] for r in rows], *WIRING[w], f"{w} student")
        for key, ls, label in (("shrink", "--", "teacher, each signal used alone"), ("pool", ":", "teacher, group pooled")):
            xs = sorted({t["alpha"] for t in theory if t.get("c") == c and "tau2" not in t})
            ax.plot(xs, [np.mean([t[key] for t in theory if t.get("c") == c and t.get("alpha") == a and "tau2" not in t]) for a in xs],
                    ls, color=MUTED, lw=1.3, label=label)
        ax.set(title=f"Signal correlation c = {c:g}", xlabel=r"sensing noise scale $\alpha$", ylabel="log F on fresh environments", ylim=(-52, 2))
    axes[0].legend(loc="lower left", fontsize=8)
    ax = axes[2]
    rows = sorted((r for r in grid["d2"] if r["alpha"] == 1.0), key=lambda r: r["c"])
    x = [r["c"] for r in rows]
    mean_line(ax, x, [r["gap"] for r in rows], INK, "o", "simulated")
    pred = [np.mean([t["pool"] - t["shrink"] for t in theory if t.get("c") == c and t.get("alpha") == 1.0 and "tau2" not in t]) for c in x]
    ax.plot(x, pred, "--", color=MUTED, lw=1.3, marker="D", ms=5, mfc="white", label="predicted from teacher")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(title=r"Dense advantage at $\alpha$ = 1", xlabel="signal correlation c", ylabel="log F, dense minus sparse")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig("results/figures/pilot_d2.png")


def fig_d3():
    """D3: gain in log F from evolvable noise, against the bet-hedging prediction, the tolerance and the sensing noise."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
    ax = axes[0]
    for w, key in (("sparse", "pred_shrink"), ("dense", "pred_pool")):
        pts = [(t[key], t[f"gain_{w}"]) for t in theory if "tau2" not in t and t.get(f"gain_{w}") is not None]
        ax.plot(*zip(*pts), WIRING[w][1], color=WIRING[w][0], ms=5.5, mec="white", mew=0.8, label=f"{w} student", ls="")
    lim = [0, max(max(t.get("pred_shrink", 0) for t in theory if "tau2" not in t), 20) * 1.05]
    ax.plot(lim, lim, color=MUTED, lw=0.8)
    ax.set(title="Gain from evolved noise", xlabel="predicted gain (bet-hedging, from teacher)", ylabel="simulated gain in log F", xlim=lim, ylim=lim)
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    for seed, fill in ((100, BLUE), (200, "white")):
        rows = sorted((t for t in theory if t.get("tau2") and t["seed"] == seed), key=lambda t: t["tau2"])
        if rows:
            ax.plot([t["tau2"] for t in rows], [t["pred_shrink"] for t in rows], "--", color=MUTED, lw=1.2, label="predicted" if seed == 100 else None)
            ax.plot([t["tau2"] for t in rows], [t["gain_sparse"] for t in rows], "o", color=BLUE, mfc=fill, ms=6.5, mew=1.5, ls="", label=f"simulated, seed {seed}")
    ax.set(title="Gain against tolerance (sparse, c = 0)", xlabel=r"tolerance $\tau^2$", ylabel="gain in log F", xscale="log")
    ax.legend(loc="upper right", fontsize=8)
    for ax, c in zip(axes[2:], (0.0, 0.7)):
        rows = sorted((r for r in grid["d3"] if r["c"] == c and r.get("sparse", {}).get("gain")), key=lambda r: r["alpha"])
        for w in ("sparse", "dense"):
            keep = [r for r in rows if r[w]["gain"]]
            mean_line(ax, [r["alpha"] for r in keep], [r[w]["gain"] for r in keep], *WIRING[w], f"{w} student")
        ax.set(title=f"Gain against sensing noise, c = {c:g}", xlabel=r"sensing noise scale $\alpha$", ylabel="gain in log F", ylim=(-1, 21))
    axes[2].legend(loc="upper left", fontsize=8)
    fig.savefig("results/figures/pilot_d3.png")


def fig_d1():
    """D1: weight correlation between pairs of final networks, by kind of pair, teacher and number of environments."""
    pairs = json.load(open(SUM + "pilot_teacher_d1_pairs.json"))
    cats = ["GD, same start", "GD, different starts", "between, same start", "between, different starts", "SSWM, same start", "SSWM, different starts"]
    names = ["gradient descent, same start", "gradient descent, different starts", "SSWM vs gradient descent, same start",
             "SSWM vs gradient descent, different starts", "SSWM, same start", "SSWM, different starts"]
    colors = [AQUA, AQUA, MUTED, MUTED, VIOLET, VIOLET]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True, sharex=True, constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, key in zip(axes, ("100|24", "100|96", "200|24", "200|96")):
        for i, (cat, col) in enumerate(zip(cats, colors)):
            v = np.array(pairs[key][cat])
            if len(v):
                ax.plot(v[:, 0], i + rng.uniform(-0.18, 0.18, len(v)), "o", color=col, alpha=0.45, ms=4, mew=0)
                ax.plot([v[:, 0].mean()] * 2, [i - 0.32, i + 0.32], color=INK, lw=1.8)
        seed, K = key.split("|")
        ax.set(title=f"Teacher {seed}, {K} environments", xlim=(0.15, 1.03))
        ax.grid(axis="y", visible=False)
    fig.supxlabel("weight correlation between two final networks (each point is one pair of runs; bar = mean)", fontsize=9, color=INK)
    axes[0].set_yticks(range(len(cats)), names)
    axes[0].tick_params(axis="y", colors=INK)
    axes[0].invert_yaxis()
    fig.savefig("results/figures/pilot_d1.png")


if __name__ == "__main__":
    fig_d1()
    fig_d2()
    fig_d3()
