"""D2 quick pilot: which K does each mode fit? Reads runs/ for configs/quick/d2_*.yaml; run from the repo root.

Writes results/summaries/pilots/quick_d2.json and results/figures/quick_d2.png. A run is fit if its best
log F exceeds -0.5. Mode 2 comes from pilot 13 (noise-free screen, 3,000 Adam steps, its final log F).
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from grnnn import runs

ROOT, OUT = runs.ROOT, runs.ROOT / "results"
INK, MUTED, RULE = "#0b0b0b", "#52514e", "#d9d8d3"
COLORS = {1: "#1baf7a", 2: "#2a78d6", 3: "#eb6834"}
MARKER = {1: "s", 2: "o", 3: "^"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

if __name__ == "__main__":
    rows = []
    for f in sorted((ROOT / "configs/quick").glob("d2_*.yaml")):
        cfg = runs.check_config(yaml.safe_load(f.read_text()))
        d = ROOT / "runs" / f"{runs.config_hash(cfg)}_seed0"
        if not (d / "manifest.json").exists() or json.loads((d / "manifest.json").read_text())["status"] != "finished":
            continue
        with open(d / "scalars.csv") as g:
            v = [float(r["log_f"]) for r in csv.DictReader(g)]
        info = json.loads((d / "result.json").read_text())["info"]
        rows.append({"mode": cfg["mode"], "K": cfg["K"], "gamma": cfg["gamma"], "best": max(v), "steps": len(v), "fit": max(v) > -0.5, "stopped_when_fit": json.loads((d / "result.json").read_text())["reason"] == "target", "kappa_eff": info["kappa_eff"], "start": v[0]})
    for r in json.loads((OUT / "summaries/pilots/pilot13.json").read_text())["screen"]:
        if r["mode"] == 2 and r["delta_over_tau"] == 2:
            rows.append({"mode": 2, "K": r["K"], "gamma": r["gamma"], "best": r["logF"], "steps": 3000, "fit": r["logF"] > -0.5, "stopped_when_fit": False, "kappa_eff": r["info"]["kappa_eff"], "start": None})
    (OUT / "summaries/pilots/quick_d2.json").write_text(json.dumps(rows, indent=1) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for ax, g in zip(axes, (0.5, 1.0)):
        for m in (1, 2, 3):
            pts = sorted((r["K"], r["best"], r["stopped_when_fit"]) for r in rows if r["mode"] == m and r["gamma"] == g)
            for done in (True, False):  # hollow = stopped at the fit line (true value not known), filled = ran to the end
                sub = [(k, y) for k, y, stop in pts if stop == done]
                if sub:
                    ax.plot(*zip(*sub), color=COLORS[m], marker=MARKER[m], ls="none", ms=9, mfc="white" if done else COLORS[m], mew=2,
                            label=f"mode {m}" + (" (fit, stopped)" if done else ""))
        ax.axhline(-0.5, color=RULE, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_title(f"δ/τ = 2, γ = {g}", loc="left")
        ax.set_xlabel("number of environments K")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(RULE)
    axes[0].set_ylabel("best mean log F (fit above -0.5)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(OUT / "figures/quick_d2.png", dpi=150)
    print(OUT / "figures/quick_d2.png")
    for r in rows:
        print(r)
