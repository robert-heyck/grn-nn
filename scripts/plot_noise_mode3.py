"""Plot pilot 16: fitness and every regulator's noise for each setting. Run from the repo root.

Columns: settings. Rows: log F (noise-free gray, noisy blue, noisy averages without spread orange);
transcription noise; activity noise of every regulator (thin) with their mean (bold). Steps on a log axis.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW, OUT = Path("runs/pilot16"), Path("results/figures")
BLUE, ORANGE, INK, MUTED, RULE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d3"
TITLES = {"d1_K16_dt16_g1.0": "D1, K = 16 (below)", "d1_K24_dt16_g1.0": "D1, K = 24 (near)", "d1_K32_dt16_g1.0": "D1, K = 32 (above)",
          "full_K224_dt40_g1.0": "full, K = 224 (above)"}
SEEDED = {f"d1_K{K}_dt16_g1.0_s{s}": f"D1, K = {K}, seed {s}" for K in (16, 24) for s in (100, 200)}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["seeds"]:
        TITLES = {"d1_K16_dt16_g1.0": "D1, K = 16, seed 0", "d1_K24_dt16_g1.0": "D1, K = 24, seed 0"} | SEEDED
    name = "pilot16_seeds" if sys.argv[1:] == ["seeds"] else "pilot16_trajectories"
    tags = [t for t in TITLES if (RAW / f"noisy_{t}.npz").exists() and (RAW / f"clean_{t}.npz").exists()]
    fig, axes = plt.subplots(3, len(tags), figsize=(4.4 * len(tags) + 0.8, 9), sharex="col", squeeze=False, layout="constrained")
    for j, tag in enumerate(tags):
        c, z = np.load(RAW / f"clean_{tag}.npz"), np.load(RAW / f"noisy_{tag}.npz")
        a = axes[0, j]
        a.plot(c["steps"] + 1, c["logF"], color="#8d8c86", lw=2, label="no noise")
        a.plot(z["eval_steps"] + 1, z["eval_logF"], color=BLUE, lw=2, label="evolvable noise")
        a.plot(z["mean_steps"] + 1, z["mean_only"], color=ORANGE, lw=1.6, label="noisy averages, no spread")
        a.set_yscale("symlog", linthresh=1)
        a.set_title(TITLES[tag], fontsize=11, loc="left")
        for row, key, color, label in ((1, "eta", BLUE, "transcription noise σ"), (2, "zeta", ORANGE, "activity noise σ")):
            b = axes[row, j]
            b.plot(z["steps"] + 1, z[key], color=color, lw=0.7, alpha=0.4, rasterized=True)
            b.plot(z["steps"] + 1, z[key].mean(1), color=INK, lw=2)
            b.set_yscale("log")
            if j == 0:
                b.set_ylabel(label)
        axes[2, j].set_xlabel("step")
    axes[0, 0].set_ylabel("mean log F")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(RULE)
        ax.tick_params(color=RULE)
        ax.set_xscale("log")
        ax.set_xlim(1, None)
    fig.suptitle("Mode 3, large fast noise (start σ = 0.5, ρ = 10), γ = 1: fitness and the noise of every regulator", fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    print(OUT / f"{name}.png", tags)
