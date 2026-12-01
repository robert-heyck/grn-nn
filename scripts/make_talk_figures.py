"""Five summary figures of the teacher-design results, one message each (for the presentation; see docs/PILOT_LOG.md).

Run from the repository root after the summary scripts (pilot_grid_summary.py, pilot_theory.py, pilot_d1_pairs.py,
pilot_followup.py). Writes results/figures/talk_1_d1_pairs.png, talk_2_d1_mutation.png, talk_3_d2_dense.png,
talk_4_d3_hedging.png, talk_5_d3_wiring.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grnnn.network import load_network

SUM, FIG = "results/summaries/", "results/figures/"
BLUE, ORANGE, AQUA, VIOLET, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#1f1f1e", "#6b6a64", "#e4e3dd"
WIRING = {"sparse": (BLUE, "o"), "dense": (ORANGE, "s")}  # color and marker of each wiring, the same in every figure
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 170})
theory = json.load(open(SUM + "pilot_teacher_theory.json"))["rows"]
grid = json.load(open(SUM + "pilot_teacher_d23_grid_summary.json"))
follow = json.load(open(SUM + "pilot_teacher_followup.json"))
pairs = json.load(open(SUM + "pilot_teacher_d1_pairs.json"))


def mean_line(ax, x, groups, color, marker, label, ls="-"):
    """Per-seed values as faint points and their mean as a line. groups: one list of values per x."""
    for xi, v in zip(x, groups):
        ax.plot([xi] * len(v), v, marker, color=color, alpha=0.3, ms=4.5, mew=0)
    ax.plot(x, [np.mean(v) for v in groups], ls, color=color, marker=marker, ms=7, lw=2, label=label, mec="white", mew=1)


def fig1():
    """D1: similarity of two final networks by kind of pair (weights, 96 environments; outputs on new signals, 24 and 96)."""
    cats = ["GD, same start", "GD, different starts", "between, same start", "between, different starts", "SSWM, same start", "SSWM, different starts"]
    names = ["gradient descent, same start", "gradient descent, different starts", "SSWM vs gradient descent, same start",
             "SSWM vs gradient descent, different starts", "SSWM, same start", "SSWM, different starts"]
    colors = [AQUA, AQUA, MUTED, MUTED, VIOLET, VIOLET]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True, constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, (cat, col) in enumerate(zip(cats, colors)):
        v = np.concatenate([np.array(pairs[f"{s}|96"][cat]) for s in (100, 200, 300)])  # (pairs, 2): weight correlation, output difference
        axes[0].plot(v[:, 0], i + rng.uniform(-0.2, 0.2, len(v)), "o", color=col, alpha=0.45, ms=4.5, mew=0)
        axes[0].plot([v[:, 0].mean()] * 2, [i - 0.34, i + 0.34], color=INK, lw=2)
        axes[0].text(1.06, i, f"{v[:, 0].mean():.2f}", va="center", ha="left", color=INK, fontsize=9)
        for K, fill, off in ((24, "white", -0.14), (96, col, 0.14)):
            w = np.concatenate([np.array(pairs[f"{s}|{K}"][cat]) for s in (100, 200, 300)])[:, 1]
            axes[1].plot(w, i + off + rng.uniform(-0.07, 0.07, len(w)), "o", color=col, mfc=fill, alpha=0.5, ms=4.5, mew=0.8)
            axes[1].plot([w.mean()] * 2, [i + off - 0.13, i + off + 0.13], color=INK, lw=2)
    axes[0].set(title="Weights of two final networks", xlim=(0.15, 1.14),
                xlabel="weight correlation (96 training environments)\npoint = one pair of runs, bar = mean")
    axes[0].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set(title="Outputs of the two networks on new signals",
                xlabel="output difference, in units of the tolerance per gene\nopen: 24 training environments; filled: 96")
    for ax in axes: ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(cats)), names); axes[0].tick_params(axis="y", colors=INK); axes[0].invert_yaxis()
    fig.savefig(FIG + "talk_1_d1_pairs.png")


def fig2():
    """D1: weight correlation and total weight against the SSWM mutation size."""
    M = follow["mutation"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    ax = axes[0]
    for seed, K in sorted({(r["seed"], r["K"]) for r in M if "sigma_m" in r}):
        rows = sorted((r for r in M if r.get("sigma_m") and (r["seed"], r["K"]) == (seed, K)), key=lambda r: r["sigma_m"])
        main = (seed, K) == (100, 24)  # the set with the most mutation sizes is drawn bold, the others faint
        style = dict(lw=2.2 if main else 1, alpha=1 if main else 0.55, ms=7 if main else 4, mec="white", mew=1 if main else 0.5)
        for key, color, marker, label in (("same", VIOLET, "o", "two SSWM runs, same start"), ("between", INK, "s", "SSWM run and gradient descent run, same start")):
            v = [(r["sigma_m"], np.mean(r[key])) for r in rows if r[key]]
            ax.plot(*zip(*v), color=color, marker=marker if K == 24 else "^", label=label if main else None, ls="-" if K == 24 else "--", **style)
    gd_diff = np.mean([np.mean(r["gd_diff"]) for r in M if "gd_diff" in r])
    ax.axhline(1.0, color=AQUA, lw=1.8, label="two gradient descent runs, same start")
    ax.axhline(gd_diff, color=AQUA, lw=1.8, ls=":", label="two gradient descent runs, different starts")
    ax.set(title="Smaller mutations: SSWM ends where gradient descent ends", ylim=(0.2, 1.03), ylabel="weight correlation of two final networks",
           xlabel="SSWM mutation size (standard deviation of one mutation)")
    ax.legend(loc="lower left", fontsize=8.5, title="solid: 24 environments (3 teachers); dashed: 96", title_fontsize=8)
    ax = axes[1]
    for K, ls, marker in ((24, "-", "o"), (96, "--", "^")):
        rows = sorted((r for r in M if r.get("sigma_m") and (r["seed"], r["K"]) == (100, K)), key=lambda r: r["sigma_m"])
        ax.plot([r["sigma_m"] for r in rows], [r["sumW"] for r in rows], ls, color=VIOLET, marker=marker, lw=2.2, ms=7, mec="white", mew=1, label=f"SSWM, {K} environments")
        gd = [r["gd_sumW"] for r in M if "gd_sumW" in r and (r["seed"], r["K"]) == (100, K)][0]
        ax.axhline(gd, color=AQUA, lw=1.8, ls=ls, label=f"gradient descent, {K} environments")
    ax.set(title="The excess weight of SSWM networks disappears", ylabel="sum of absolute weights of the final network", xlabel="SSWM mutation size", ylim=(0, 1300))
    ax.legend(loc="upper left", fontsize=8.5)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks([0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1]); ax.set_xticklabels(["0.003", "0.006", "0.0125", "0.025", "0.05", "0.1"]); ax.minorticks_off()
    fig.savefig(FIG + "talk_2_d1_mutation.png")


def fig3():
    """D2: fitness of sparse and dense students without evolvable noise, against sensing noise and signal correlation."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    for ax, c in zip(axes[:2], (0.0, 0.7)):
        rows = sorted((r for r in grid["d2"] if r["c"] == c), key=lambda r: r["alpha"])
        x = [r["alpha"] for r in rows]
        for w in ("sparse", "dense"):
            mean_line(ax, x, [r[w] for r in rows], *WIRING[w], f"{w} student")
        # with c = 0 the pooled estimate equals the single-signal one, so the two references are one line
        refs = (("shrink", "--", "reference: each signal used alone"), ("pool", ":", "reference: signals of a group pooled"))
        for key, ls, label in (refs if c > 0 else (("shrink", "--", "reference (the two references coincide)"),)):
            xs = sorted({t["alpha"] for t in theory if t.get("c") == c and "tau2" not in t})
            ax.plot(xs, [np.mean([t[key] for t in theory if t.get("c") == c and t.get("alpha") == a and "tau2" not in t]) for a in xs],
                    ls, color=MUTED, lw=1.4, label=label)
        ax.set(xlabel=r"sensing noise scale $\alpha$", ylabel="log F on new environments", ylim=(-52, 2))
    axes[0].set_title("Independent signals (c = 0): no difference"); axes[1].set_title("Correlated signals (c = 0.7): dense is ahead")
    for ax in axes[:2]: ax.legend(loc="lower left", fontsize=8.5)
    ax = axes[2]
    rows = sorted((r for r in grid["d2"] if r["alpha"] == 1.0), key=lambda r: r["c"])
    x = [r["c"] for r in rows]
    mean_line(ax, x, [r["gap"] for r in rows], INK, "o", "trained students")
    pred = [np.mean([t["pool"] - t["shrink"] for t in theory if t.get("c") == c and t.get("alpha") == 1.0 and "tau2" not in t]) for c in x]
    ax.plot(x, pred, "--", color=MUTED, lw=1.4, marker="D", ms=5.5, mfc="white", label="between the two references")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(title=r"Advantage grows with correlation ($\alpha$ = 1)", xlabel="correlation of signals within a group, c", ylabel="log F, dense minus sparse")
    ax.set_xticks(x); ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(FIG + "talk_3_d2_dense.png")


def fig4():
    """D3: gain from evolvable noise against the bet-hedging prediction, and against the tolerance."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
    ax = axes[0]
    n = 0
    for w, key in (("sparse", "pred_shrink"), ("dense", "pred_pool")):
        pts = [(t[key], t[f"gain_{w}"]) for t in theory if "tau2" not in t and t.get(f"gain_{w}") is not None]
        n += len(pts)
        ax.plot(*zip(*pts), WIRING[w][1], color=WIRING[w][0], ms=6, mec="white", mew=0.8, label=f"{w} student", ls="")
    lim = [0, 33]
    ax.plot(lim, lim, color=MUTED, lw=0.9)
    ax.text(30, 31.2, "equal", color=MUTED, fontsize=8.5, rotation=45, ha="center", va="center")
    ax.set(title="Benefit of noise: predicted against simulated", xlabel="predicted gain in log F (bet-hedging theory, from the teacher alone)",
           ylabel="simulated gain in log F", xlim=lim, ylim=lim)
    ax.text(0.98, 0.04, f"{n} runs: every seed, correlation and\nsensing noise level with noisy sensing", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ax.legend(loc="upper left", fontsize=8.5)
    ax = axes[1]
    for seed, fill in ((100, BLUE), (200, "white")):
        rows = sorted((t for t in theory if t.get("tau2") and t["seed"] == seed), key=lambda t: t["tau2"])
        ax.plot([t["tau2"] for t in rows], [t["pred_shrink"] for t in rows], "--", color=MUTED, lw=1.3, label="predicted" if seed == 100 else None)
        ax.plot([t["tau2"] for t in rows], [t["gain_sparse"] for t in rows], "o", color=BLUE, mfc=fill, ms=7.5, mew=1.6, ls="", label=f"simulated, teacher {seed // 100}")
    ax.set(title="The benefit vanishes at loose tolerance", xlabel=r"tolerance $\tau^2$ (width of the fitness function, squared)", ylabel="gain in log F", xscale="log")
    ax.set_xticks([0.5, 1.5, 4.5, 15]); ax.set_xticklabels(["0.5", "1.5", "4.5", "15"]); ax.minorticks_off()
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(FIG + "talk_4_d3_hedging.png")


def fig5():
    """D3: gain of each wiring against the correlation, and the regulators whose sensing turns noisy."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    R = follow["d3c"]
    cs = sorted({r["c"] for r in R})
    for w in ("sparse", "dense"):
        mean_line(ax, cs, [[r[f"gain_{w}"] for r in R if r["c"] == c] for c in cs], *WIRING[w], f"{w} student")
        ax.plot(cs, [np.mean([r[f"pred_{w}"] for r in R if r["c"] == c]) for c in cs], "--", color=WIRING[w][0], lw=1.3, alpha=0.8, label=f"{w}, predicted")
    ax.set(title="The dense wiring needs noise less the more it can pool", xlabel="correlation of signals within a group, c",
           ylabel=r"gain in log F from evolvable noise ($\alpha$ = 1)", ylim=(0, 19))
    ax.set_xticks(cs); ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    # regulators whose sensor noise exceeds 0.3, counted over all runs with evolvable noise at alpha = 1
    names = load_network("data/processed")["nodes"]["name"].tolist()
    count = {w: np.zeros(248) for w in WIRING}
    n = {w: 0 for w in WIRING}
    for tag in "cdefg":
        for k, r in json.load(open(SUM + f"pilot_teacher_d23_{tag}.json")).items():
            if k.endswith("a1.0|noise1"):
                w = k.split("|")[0]
                count[w] += np.array(r["sensor_noise"]) > 0.3; n[w] += 1
    total = count["sparse"] + count["dense"]
    top = np.argsort(-total)[:10]
    ax = axes[1]
    left = np.zeros(len(top))
    for w in ("sparse", "dense"):
        ax.barh(range(len(top)), count[w][top], left=left, color=WIRING[w][0], height=0.62, edgecolor="white", linewidth=1.5, label=f"{w} student ({n[w]} runs)")
        left += count[w][top]
    for i, t in enumerate(top): ax.text(total[t] + 0.5, i, f"{int(total[t])}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(top)), [names[t] for t in top]); ax.tick_params(axis="y", colors=INK); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set(title="Noise evolves in the sensing of global regulators", xlabel=f"runs in which the regulator's sensing noise evolved above 0.3\n(of {n['sparse'] + n['dense']} runs at " + r"$\alpha$ = 1)", xlim=(0, n["sparse"] + n["dense"] + 3))
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(FIG + "talk_5_d3_wiring.png")


for f in (fig1, fig2, fig3, fig4, fig5):
    f()
print("wrote results/figures/talk_1..5")
