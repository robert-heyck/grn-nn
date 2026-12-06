"""Presentation figures in the layout of 2026-11-28 (teacher design; see docs/PILOT_LOG.md). One function per slide.

Run from the repository root after the summary scripts (pilot_d1_talk.py for D1). Writes results/figures/pres_*.png:
  pres_d1_1.png  D1 (a, b): one long gradient descent run and one long SSWM run, loss on the training and on new environments.
  pres_d1_2.png  D1 (c, d, e): similarity of final networks by kind of pair (weights; outputs on new signals) and
                 weight correlation against the SSWM mutation size.
                 These two are the version with gradient descent on 16 environments per step and SSWM on all 96. The other
                 versions (pilot_d1_talk.py) are pres_d1_all_*.png (both on all 96), pres_d1_minibatch_*.png (both on 16,
                 compared at training log F -3.3) and pres_d1_minibatch_small_*.png (both on 16, SSWM mutation size 0.0125).
  pres_d2_1.png  D2 (a, b): sparse and dense student from the same start, loss on new environments, (a) c = 0 (b) c = 0.7.
  pres_d3_1.png  D3 (a, b): the same with evolvable noise, with the loss of the same network with its noise switched off,
                 and below the number of noisy regulators; (a) independent and (b) correlated signals, noisy sensing.
                 pres_d3_backup_exact_sensing.png: (a) exact and (b) noisy sensing, both with c = 0.7 (backup).
  pres_d2_2.png  D2 (c, d, e): final fitness of the two wirings against the sensing noise (independent, correlated signals)
                 and the dense advantage against the correlation.
  pres_d3_2.png  D3 (c, d, e): gain from evolvable noise against the bet-hedging prediction; one output gene under the
                 evolved noise, sparse against dense (pilot_gene_panel.py); gain of each wiring against the correlation.
The trajectories (D2, D3 slide 1) are those of seed 100 (tag tj100, pilot_teacher.py d23 --fine). The second slides of D2
and D3 use the dense students started from the sparse student's start (pilot_shared_start.py), over the seeds run so far.
Usage: python scripts/make_pres_figures.py [d1] [d2] [d3] (default: every figure whose summary exists).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUM, FIG = "results/summaries/", "results/figures/"
BLUE, ORANGE, AQUA, VIOLET, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#1f1f1e", "#6b6a64", "#e4e3dd"
METHOD = {"gd": (AQUA, "gradient descent"), "sswm": (VIOLET, "SSWM")}  # color and name of each method, the same in every panel
DARKRED = "#8f1d14"  # the dense network with its pooling connections removed (set apart from the dense orange)
WIRING = {"sparse": BLUE, "dense": ORANGE}  # color of each wiring, the same in every panel
NOISY = 0.3  # a regulator counts as noisy when the standard deviation of its noise exceeds this (noise starts at 0.1)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 170})


def panel_label(ax, letter):
    """Bold panel letter above the top left corner of an axis."""
    ax.text(-0.02, 1.13, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK, ha="right", va="bottom")


D1_FILES = {"mixed": "pres_d1", "all": "pres_d1_all", "minibatch": "pres_d1_minibatch", "minibatch_small": "pres_d1_minibatch_small"}


def plain_log_ticks(ax):
    """Plain numbers (0.1, 0.3, 1, ...) instead of powers of ten on a logarithmic loss axis."""
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if lo <= t <= hi]
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()


def d1():
    """D1, 96 training environments, one pair of slides per version (see pilot_d1_talk.py for the versions).

    Slide 1: (a, b) one long run per method from the same start. Slide 2: (c, d) pairs of final networks, (e) mutation size.
    """
    for version, D in json.load(open(SUM + "pilot_teacher_d1_talk.json"))["versions"].items():
        d1_version(D, D1_FILES[version])


def d1_version(D, name):
    """The two slides of one version D (a dict written by pilot_d1_talk.py), saved as <name>_1.png and <name>_2.png."""
    fig = plt.figure(figsize=(10.5, 3.9), constrained_layout=True)
    d1_top(fig, D)
    fig.savefig(FIG + name + "_1.png")
    plt.close(fig)
    fig = plt.figure(figsize=(14 if D["mutation"] else 9.5, 4.5), constrained_layout=True)
    d1_bottom(fig, D)
    fig.savefig(FIG + name + "_2.png")
    plt.close(fig)


def d1_top(fig, D):
    """D1 (a, b) drawn into fig (a figure or subfigure): loss on the training and on new environments, one run per method."""
    level, shown = D["level"], D["traj_level"]  # stopping level of the compared networks; level the long runs are shown up to
    # what each method uses per step and the fitness at which networks are compared are stated on the slide in words
    # (D["gd"], D["sswm"], D["level"]); the figure carries no header
    axes = fig.subplots(1, 2, sharey=True)
    for m, (color, label) in METHOD.items():
        c = np.array(D["curves"][m])  # (records, 3): step, training log F (all 96 environments), log F on new environments
        end = int(np.argmax(c[:, 1] >= shown)) if (c[:, 1] >= shown).any() else len(c) - 1  # first record at the common level
        c = c[: end + 1]
        t = c[:, 0] / c[-1, 0]  # time as a fraction of the time this run needs to reach the common level
        for ax, col in zip(axes, (1, 2)):
            ax.plot(t, -c[:, col], color=color, lw=2, label=label)
            ax.plot(t[-1], -c[-1, col], "o", color=color, ms=6, mec="white", mew=1)
    for ax, title in zip(axes, ("Training environments", "New environments")):
        # time axis linear up to 0.001 (so that the common start, time 0, is visible), logarithmic after
        ax.set_xscale("symlog", linthresh=1e-3, linscale=0.35)
        ax.set(yscale="log", title=title, xlabel="Time (fraction of run)", xlim=(0, 1.25))
        ax.set_xticks([0, 1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "1"]); ax.minorticks_off()
        if level < shown - 0.01:  # the compared networks were stopped earlier than the end of the long runs
            ax.axhline(-level, color=MUTED, lw=0.9, ls="--")
    plain_log_ticks(axes[0])
    axes[0].set_ylabel(r"loss ($-\log F$)")
    axes[0].legend(loc="upper right", fontsize=10)
    for ax, letter in zip(axes, "ab"): panel_label(ax, letter)


def d1_bottom(fig, D):
    """D1 (c, d, e) drawn into fig: (c) weights and (d) outputs of pairs of final networks, (e) weight correlation
    against the mutation size (if the version has several sizes)."""
    M = D["mutation"]
    panels = 3 if M else 2
    axes = fig.subplots(1, panels, gridspec_kw={"width_ratios": [1, 1, 1.1][:panels]})
    rows = [("GD, same start", "GD, same start", AQUA), ("GD, different starts", "GD, diff. starts", AQUA),
            ("between, same start", "SSWM vs GD, same start", MUTED), ("between, different starts", "SSWM vs GD, diff. starts", MUTED),
            ("SSWM, same start", "SSWM, same start", VIOLET), ("SSWM, different starts", "SSWM, diff. starts", VIOLET),
            ("gd", "GD vs teacher", AQUA), ("sswm", "SSWM vs teacher", VIOLET)]  # GD = gradient descent
    rng = np.random.default_rng(0)
    for i, (key, _, color) in enumerate(rows):
        teacher = key in D["teacher"]
        v = np.array(D["teacher"][key] if teacher else D["pairs"][key])  # (pairs or runs, 2): weight correlation, output difference
        y = i + 0.6 * teacher  # the two comparisons with the teacher are set apart from the six kinds of pair
        if not len(v):  # gradient descent on all environments has no randomness: two runs from one start are the same run,
            v = np.array([[1.0, 0.0]])  # so correlation 1 and output difference 0 by construction (drawn as a sanity check)
        for ax, col in zip(axes[:2], (0, 1)):
            ax.plot(v[:, col], y + rng.uniform(-0.2, 0.2, len(v)), "D" if teacher else "o", color=color, alpha=0.45, ms=4.5, mew=0)
            ax.plot([v[:, col].mean()] * 2, [y - 0.34, y + 0.34], color=INK, lw=2)
            ax.text(1.02, y, f"{v[:, col].mean():.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left", color=INK, fontsize=9)
    ypos = [i + 0.6 * (r[0] in D["teacher"]) for i, r in enumerate(rows)]
    far = max([x[1] for c in D["pairs"].values() for x in c] + [x[1] for c in D["teacher"].values() for x in c])
    axes[0].set(title="Weights of two final networks", xlim=(0.15, 1.03), xlabel="weight correlation")
    axes[0].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set(title="Their outputs on new signals", xlim=(-0.05 * far, 1.08 * far), xlabel=r"output difference on new signals ($\tau$)")
    for ax in axes[:2]:
        ax.grid(axis="y", visible=False); ax.set_ylim(ypos[-1] + 0.6, -0.6)
        ax.axhline(5.8, color=GRID, lw=1)
    axes[0].set_yticks(ypos, [r[1] for r in rows]); axes[0].tick_params(axis="y", colors=INK)
    axes[1].set_yticks(ypos, [""] * len(rows)); axes[1].tick_params(axis="y", length=0)
    if M:
        ax, R = axes[2], M["rows"]
        # only the comparison that carries the claim: an SSWM run against the gradient descent run from the same start, with
        # the value for two gradient descent runs from the same start as the ceiling (the summary also holds the pairs of
        # two SSWM runs, r["same"], and of gradient descent runs from different starts, M["gd_diff"])
        pts = [(r["sigma_m"], x) for r in R for x in r["between"]]
        ax.plot(*zip(*pts), "s", color=INK, alpha=0.25, ms=4, mew=0)  # single pairs
        ax.plot([r["sigma_m"] for r in R], [np.mean(r["between"]) for r in R], color=INK, marker="s", lw=2.2, ms=7, mec="white", mew=1, label="SSWM vs GD, same start")
        ax.axhline(np.mean(M["gd_same"]) if M["gd_same"] else 1.0, color=AQUA, lw=1.8, label="GD vs GD, same start")
        sizes = [r["sigma_m"] for r in R]
        ax.set(xscale="log", title="Smaller mutations close the gap", ylim=(0.5, 1.03), ylabel="weight correlation of two final networks",
               xlabel="SSWM mutation size", xlim=(min(sizes) / 1.4, max(sizes) * 1.4))
        ax.set_xticks(sizes); ax.set_xticklabels([f"{x:g}" if x >= 0.0125 else f"{x:.3f}" for x in sizes]); ax.minorticks_off()
        ax.legend(loc="lower left", fontsize=9)
    for ax, letter in zip(axes, "cde"): panel_label(ax, letter)


def mean_line(ax, x, groups, color, marker, label, ls="-"):
    """Per-seed values as faint points and their mean as a line. groups: one list of values per x."""
    for xi, v in zip(x, groups):
        ax.plot([xi] * len(v), v, marker, color=color, alpha=0.3, ms=4.5, mew=0)
    ax.plot(x, [np.mean(v) for v in groups], ls, color=color, marker=marker, ms=7, lw=2, label=label, mec="white", mew=1)


def time_axis(ax, steps=4000):
    """Time axis in training steps: linear up to step 10 (so that the common start, step 0, is visible), logarithmic after."""
    ax.set_xscale("symlog", linthresh=10, linscale=0.35)
    ax.set_xlim(0, steps * 1.08)
    ax.set_xticks([0, 10, 100, 1000, steps]); ax.set_xticklabels(["0", "10", "100", "1,000", f"{steps:,}"]); ax.minorticks_off()


def smooth(v):
    """Running mean of a per-step series over a window that grows with the step (step/20 on each side), for a logarithmic time axis."""
    v = np.asarray(v)
    return np.array([v[max(0, t - t // 20) : t + t // 20 + 1].mean() for t in range(len(v))])


ABLATION_RUNS = [f"dense|c{c}|a1.0|noise{n}" for c in (0.0, 0.7) for n in (0, 1)]  # dense runs repeated with the ablation recorded


def trajectories():
    """Trajectories of seed 100: {run key: trajectory}. Sparse runs from tag tj100. Dense runs from tag tjp100 (the same
    runs repeated with the loss without pooling connections recorded, key "ablated") once all four of them exist, so
    that the two panels of a slide never differ in what they show; until then from tj100, without the ablation."""
    T = json.load(open(SUM + "pilot_teacher_traj_tj100.json"))
    f = SUM + "pilot_teacher_traj_tjp100.json"
    if os.path.exists(f):
        new = json.load(open(f))
        if all(k in new for k in ABLATION_RUNS):
            T |= new
    return T


def d2():
    """D2. Slide 1: sparse and dense student from the same start, without evolvable noise, (a) c = 0 (b) c = 0.7.
    Slide 2: (c, d) final log F against the sensing noise, (e) dense advantage against the correlation."""
    fig = plt.figure(figsize=(10.5, 3.9), constrained_layout=True)
    d2_top(fig, trajectories())
    fig.savefig(FIG + "pres_d2_1.png")
    plt.close(fig)
    if not os.path.exists(SUM + "pilot_teacher_shared_start.json"):
        return
    fig = plt.figure(figsize=(12.5, 4.1), constrained_layout=True)
    d2_bottom(fig, json.load(open(SUM + "pilot_teacher_shared_start.json")))
    fig.savefig(FIG + "pres_d2_2.png")
    plt.close(fig)


def d2_top(fig, T):
    """D2 (a, b) drawn into fig: loss on new environments along training, trajectories T, (a) c = 0 (b) c = 0.7."""
    axes = fig.subplots(1, 2, sharey=True)
    for ax, c, title in zip(axes, (0.0, 0.7), (r"Independent signals (c = 0), $\alpha$ = 1", r"Correlated signals (c = 0.7), $\alpha$ = 1")):
        for wiring, color in WIRING.items():
            e = T[f"{wiring}|c{c}|a1.0|noise0"]["eval"]  # evaluations on the fixed set of 256 new environments
            ax.plot([r["step"] for r in e], [-r["logF"] for r in e], color=color, lw=2, label=wiring)
            if "ablated" in e[0]:  # the same network at each step with its pooling connections set to zero
                ax.plot([r["step"] for r in e], [-r["ablated"] for r in e], color=DARKRED, lw=1.6, label=f"{wiring} (no pooling)")
        ax.set(yscale="log", title=title, xlabel="Time (training steps)")
        time_axis(ax)
    axes[0].set_yticks([20, 30, 50, 100]); axes[0].set_yticklabels(["20", "30", "50", "100"]); axes[0].minorticks_off()
    axes[0].set_ylabel(r"loss ($-\log F$) on 256 new envs.")
    axes[0].legend(loc="upper right", fontsize=9)
    for ax, letter in zip(axes, "ab"): panel_label(ax, letter)


def d2_bottom(fig, S, short=False):
    """D2 (c, d, e) drawn into fig, from the shared-start summary S: (c, d) final log F against the sensing noise,
    (e) dense advantage against the correlation. short: a shorter title of (e), for a figure narrower than the slide."""
    theory = [t for t in S["theory"] if "tau2" not in t]
    axes = fig.subplots(1, 3)
    for ax, c in zip(axes[:2], (0.0, 0.7)):
        rows = sorted((r for r in S["d2"] if r["c"] == c), key=lambda r: r["alpha"])
        x = [r["alpha"] for r in rows]
        for w, marker in (("sparse", "o"), ("dense", "s")):
            mean_line(ax, x, [r[w] for r in rows], WIRING[w], marker, f"{w} student")
        # references: the teacher fed the best estimate of the true signals that can be made from the sensed ones, using
        # each signal alone ("shrink") or all sensed signals of its group ("pool": the posterior mean). With c = 0 the
        # other signals of a group carry no information, so the two references are one line.
        refs = (("shrink", "--", "reference: each signal used alone"), ("pool", ":", "reference: signals of a group pooled"))
        for key, ls, label in (refs if c > 0 else (("shrink", "--", "reference"),)):
            xs = sorted({t["alpha"] for t in theory if t["c"] == c})
            ax.plot(xs, [np.mean([t[key] for t in theory if t["c"] == c and t["alpha"] == a]) for a in xs], ls, color=MUTED, lw=1.4, label=label)
        ax.set(xlabel=r"sensing noise scale $\alpha$", ylabel=r"$\log F$ (new envs.)", ylim=(-52, 2))
        ax.legend(loc="lower left", fontsize=8.5)
    axes[0].set_title("Independent signals (c = 0)"); axes[1].set_title("Correlated signals (c = 0.7)")
    ax = axes[2]
    rows = sorted((r for r in S["d2"] if r["alpha"] == 1.0), key=lambda r: r["c"])
    x = [r["c"] for r in rows]
    mean_line(ax, x, [r["gap"] for r in rows], INK, "o", None)  # (the difference between the two references is in the summary)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(title=r"Dense advantage ($\alpha$ = 1)" if short else r"Advantage grows with correlation ($\alpha$ = 1)", xlabel="correlation of signals within a group, c", ylabel=r"$\log F$, dense minus sparse")
    ax.set_xticks(x)
    for ax, letter in zip(axes, "cde"): panel_label(ax, letter)


def d3():
    """D3. Slide 1: trajectories with evolvable noise and the number of noisy regulators, a control condition (a) and noisy
    sensing of correlated signals (b); two versions that differ in the control. Slide 2: (c) predicted against simulated
    gain, (d) gain against the tolerance, (e) gain of each wiring against the correlation; the alternative shows in (e)
    the dense student's gain as a fraction of the sparse student's."""
    T = trajectories()
    # (c, alpha, title) of panels a and b: the control first
    versions = {"pres_d3_1.png": D3_CONDITIONS,
                "pres_d3_backup_exact_sensing.png": ((0.7, 0.0, r"Exact sensing ($\alpha$ = 0), c = 0.7"), (0.7, 1.0, r"Noisy sensing ($\alpha$ = 1), c = 0.7"))}
    for name, conditions in versions.items():
        fig = plt.figure(figsize=(11, 6.2), constrained_layout=True)
        d3_top(fig, T, conditions)
        fig.savefig(FIG + name)
        plt.close(fig)
    if not os.path.exists(SUM + "pilot_teacher_shared_start.json"):
        return
    fig = plt.figure(figsize=(15.5, 4.5), constrained_layout=True)
    d3_bottom(fig, json.load(open(SUM + "pilot_teacher_shared_start.json")), gene_panel())
    fig.savefig(FIG + "pres_d3_2.png")
    plt.close(fig)


D3_CONDITIONS = ((0.0, 1.0, r"Independent signals (c = 0), $\alpha$ = 1"), (0.7, 1.0, r"Correlated signals (c = 0.7), $\alpha$ = 1"))


def gene_panel():
    """The summary of pilot_gene_panel.py (expression of two output genes under the evolved noise), or None if absent."""
    f = SUM + "pilot_teacher_gene_panel.json"
    return json.load(open(f)) if os.path.exists(f) else None


def d3_top(fig, T, conditions):
    """D3 (a, b) drawn into fig: trajectories T with evolvable noise in the two conditions (c, alpha, title); above the
    loss (with the noise switched off: dashed; without pooling connections: dark red), below the number of noisy regulators."""
    axes = fig.subplots(2, 2, sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for j, (c, alpha, title) in enumerate(conditions):
        top, low = axes[0, j], axes[1, j]
        for wiring, color in WIRING.items():
            e = T[f"{wiring}|c{c}|a{alpha}|noise1"]["eval"]
            x = [r["step"] for r in e]
            top.plot(x, [-r["logF"] for r in e], color=color, lw=2, label=wiring)
            top.plot(x, [-r["noise_off"] for r in e], "--", color=color, lw=1.4, label=f"{wiring} (noise = zero)")  # same network, noise switched off
            if "ablated" in e[0]:  # same network with its noise, pooling connections set to zero
                top.plot(x, [-r["ablated"] for r in e], color=DARKRED, lw=1.6, label=f"{wiring} (no pooling)")
            # NOISY is a standard deviation in the units of the regulator's input (not in units of tau)
            low.plot(x, [sum(v > NOISY for v in r["sensor_noise"]) for r in e], color=color, lw=2, label=f"{wiring}, sensing noise")
            low.plot(x, [sum(v > NOISY for v in r["reg_promoter_noise"]) for r in e], ":", color=color, lw=1.8, label=f"{wiring}, expression noise")
        top.set(yscale="log", title=title)
        low.set(xlabel="Time (training steps)", ylim=(0, 120))
        time_axis(low)
        panel_label(top, "ab"[j])
    axes[0, 0].set_ylabel("loss (256 new envs.)"); axes[1, 0].set_ylabel(f"regulators with noise > {NOISY}")
    for ax in axes[0]:  # plain numbers on the loss axis, spaced for the range of the panel
        low_end = ax.get_ylim()[0]
        ticks = [t for t in ((15, 20, 30, 50, 100) if low_end > 5 else (0.3, 1, 3, 10, 30, 100)) if t > low_end]
        ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    axes[0, 0].legend(loc="lower left", fontsize=9); axes[1, 0].legend(loc="upper left", fontsize=8.5)


def d3_bottom(fig, S, GP, short=False):
    """D3 (c, d, e) drawn into fig, from the shared-start summary S and the gene-panel summary GP (or None): (c) simulated
    against predicted gain, (d) two output genes under the evolved noise, (e) gain of each wiring against the correlation.
    short: shorter panel titles, for a figure narrower than the slide."""
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1])
    ax_c, ax_e = fig.add_subplot(grid[0]), fig.add_subplot(grid[2])
    # (c) one point per trained pair of runs: seed x correlation x sensing noise x wiring
    ax = ax_c
    for w, key, marker in (("sparse", "pred_shrink", "o"), ("dense", "pred_pool", "s")):
        pts = [(t[key], t[f"gain_{w}"]) for t in S["theory"] if "tau2" not in t and t.get(f"gain_{w}") is not None]
        if pts:
            ax.plot(*zip(*pts), marker, color=WIRING[w], ms=6, mec="white", mew=0.8, label=w, ls="")
    lim = [0, 33]
    ax.plot(lim, lim, color=MUTED, lw=0.9)
    ax.set(title="Predicted against simulated gain" if short else "Benefit of noise: predicted against simulated", xlabel=r"predicted $\log F$ noise gain" + "\n(bet-hedging theory)", ylabel=r"simulated $\log F$ noise gain", xlim=lim, ylim=lim)
    ax.text(0.98, 0.04, "one point per seed, c, and " + r"$\alpha$", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ax.legend(loc="upper left", fontsize=9)
    # (d) two output genes under the evolved noise (pilot_gene_panel.py). Histograms of the cells' log expression relative
    # to the optimum, in the 40 environments where the sensor of the gene's main signal reads lowest (its sensing error
    # makes the reading too low) and in the 40 where it reads highest. Rows: genes; columns: too low, too high.
    corner = None  # top left of the four histograms: carries the panel's title and letter
    if GP:
        inner = grid[1].subgridspec(2, 2, wspace=0.03, hspace=0.08)
        for r, g in enumerate(GP["genes"]):
            edges, row = np.array(g["edges"]), []
            for col, (key, head) in enumerate((("low", "sensor reads too low"), ("high", "sensor reads too high"))):
                ax = fig.add_subplot(inner[r, col], sharey=row[0] if row else None)
                row.append(ax)
                corner = corner or ax
                ax.axvspan(-GP["tau"], GP["tau"], color=GRID, alpha=0.9, lw=0)       # within tau of the optimum
                ax.axvline(0, color=INK, lw=0.9, ls=(0, (4, 3)))                      # the optimum
                for w, color in WIRING.items():
                    h = g["groups"][key][w]["hist"]
                    ax.stairs(h, edges, fill=True, color=color, alpha=0.4)
                    ax.stairs(h, edges, color=color, lw=1.3, label=f"{w} {g['groups'][key][w]['within']:.0%}")
                ax.set(xlim=(edges[0], edges[-1]), yticks=[]); ax.grid(False)
                ax.legend(loc="upper left", fontsize=7.5, title=r"within $\tau$", title_fontsize=7.5, handlelength=1.0, labelspacing=0.2, borderpad=0.2, borderaxespad=0.3, alignment="left")
                if r == 0:
                    ax.text(0.5, 1.03, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color=INK)
                if col == 1:
                    ax.tick_params(axis="y", length=0)
            row[0].set_ylim(0, row[0].get_ylim()[1] * 1.12)
            row[0].set_ylabel(f"gene {g['gene']}")
            for ax in row: ax.tick_params(axis="x", labelsize=8)
            if r == 0:
                row[0].text(0.25, 0.97, "optimum", transform=row[0].get_xaxis_transform(), ha="left", va="top", fontsize=7.5, color=MUTED)
            if r == 1:  # common x label, centered under the two columns; kept out of the automatic layout, which would
                for ax in row: ax.set_xlabel(" ")  # otherwise widen the gap between the columns (a blank label keeps its height)
                row[0].text(1.0, -0.2, "log expression relative to the optimum", transform=row[0].transAxes, ha="center", va="top", fontsize=10, color=INK).set_in_layout(False)
        # title and letter of the panel, also outside the automatic layout; an empty text reserves their height
        corner.annotate(" ", (0, 1), xycoords="axes fraction", xytext=(0, 40), textcoords="offset points")
        corner.annotate(f"Two output genes under evolved noise (c = {GP['c']:g})" if short else f"Dense is closer to the optimum and hedges less (c = {GP['c']:g})", (0, 1), xycoords="axes fraction", xytext=(0, 22), textcoords="offset points",
                        fontsize=10.5, fontweight="bold", color=INK, ha="left", va="baseline").set_in_layout(False)
        corner.annotate("d", (0, 1), xycoords="axes fraction", xytext=(-6, 36), textcoords="offset points", fontsize=13, fontweight="bold", color=INK, ha="right", va="bottom").set_in_layout(False)
    # (e) gain of each wiring against the correlation: mean over the five seeds. The seeds differ in their teacher, so
    # their gains differ in scale (6 to 17); the single-seed points are in S["d3c"] and can be drawn with mean_line().
    ax, Rr = ax_e, S["d3c"]
    cs = sorted({r["c"] for r in Rr})
    for w, marker in (("sparse", "o"), ("dense", "s")):
        ax.plot(cs, [np.mean([r[f"gain_{w}"] for r in Rr if r["c"] == c]) for c in cs], color=WIRING[w], marker=marker, ms=7, lw=2, mec="white", mew=1, label=w)
    ax.set(ylabel=r"$\log F$ noise gain ($\alpha$ = 1)", ylim=(0, 14), title="Dense networks gain less from noise", xlabel="correlation of signals within a group, c")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xticks(cs)
    for ax, letter in zip((ax_c, ax_e), "ce"): panel_label(ax, letter)


FIGURES = {"d1": (d1, "pilot_teacher_d1_talk.json"), "d2": (d2, "pilot_teacher_traj_tj100.json"), "d3": (d3, "pilot_teacher_traj_tj100.json")}
if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        make, needs = FIGURES[name]
        if os.path.exists(SUM + needs):
            make()
            print("wrote figure", name)
        else:
            print(f"skipped {name}: {SUM + needs} does not exist")
