"""Plot pilot 15: fitness against step, with every regulator's noise below it on the same axis.

Reads runs/pilot15/*.npz; writes results/figures/pilot15_trajectories.png. Run from the repo root.
Rows: log F (noise-free gray, noisy blue); transcription noise of the 248 regulators; activity
noise of the sensing regulators. Columns: mode, starting noise level and relative rate rho. Steps on
a log axis. The bold black line is the mean over regulators of the row's quantity.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW, OUT = Path("runs/pilot15"), Path("results/figures")
BLUE, ORANGE, INK, MUTED, RULE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    """Hairline axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(color=RULE)
    ax.set_xscale("log")
    ax.set_xlim(1, None)


CONFIGS = [(0.01, 1), (0.5, 10)]


def main():
    """Columns: mode x noise setting. Rows: fitness, transcription noise, activity noise."""
    modes = [m for m in (2, 3) if (RAW / f"clean_m{m}_K16_dt19_g0.5.npz").exists()]
    cols = [(m, s0, r) for m in modes for s0, r in CONFIGS if (RAW / f"noisy_m{m}_K16_dt19_g0.5_s{s0}_r{r}.npz").exists()]
    fig, axes = plt.subplots(3, len(cols), figsize=(3.6 * len(cols) + 0.8, 8.5), sharex=True, sharey="row", squeeze=False, layout="constrained")
    for j, (m, s0, r) in enumerate(cols):
        clean = np.load(RAW / f"clean_m{m}_K16_dt19_g0.5.npz")
        z = np.load(RAW / f"noisy_m{m}_K16_dt19_g0.5_s{s0}_r{r}.npz")
        a = axes[0, j]
        a.plot(clean["steps"] + 1, clean["logF"], color="#8d8c86", lw=2, label="no noise")
        a.plot(z["eval_steps"] + 1, z["eval_logF"], color=BLUE, lw=2, label="evolvable noise")
        a.set_yscale("symlog", linthresh=1)
        a.set_title(f"mode {m}: start σ = {s0}, ρ = {r}", fontsize=10, loc="left")
        for row, key, color, label in ((1, "eta", BLUE, "transcription noise σ"), (2, "zeta", ORANGE, "activity noise σ")):
            b = axes[row, j]
            b.plot(z["steps"] + 1, z[key], color=color, lw=0.6, alpha=0.25, rasterized=True)
            b.plot(z["steps"] + 1, z[key].mean(1), color=INK, lw=2)
            b.set_yscale("log")
            if j == 0:
                b.set_ylabel(label)
        axes[2, j].set_xlabel("step")
    axes[0, 0].set_ylabel("mean log F")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes.flat:
        style(ax)
    fig.suptitle("Fitness and the noise of every regulator (thin lines; bold = mean). K = 16, δ/τ = 19, γ = 0.5", fontsize=12, x=0.01, ha="left")
    out = OUT / "pilot15_trajectories.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
