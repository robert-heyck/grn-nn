"""D1 quick pilot: compare SSWM and gradient descent at matched progress. Run from the repo root.

Reads runs/<hash>_seed<seed>/ of the configs in configs/quick/d1_*.yaml. For each K: initial log F,
best log F over the runs; at p' = 0.25, 0.5, 0.75, 0.9 and the end, each run's snapshot closest in log F
to the target; then all pairwise measures (metrics.compare). Writes
results/summaries/pilots/quick_d1.json and results/figures/quick_d1.png.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from grnnn import envs, fitness, metrics, model, runs

ROOT, OUT = runs.ROOT, runs.ROOT / "results"
HELD_SEED, N_HELD = 50000, 100  # held-out signals come from a different base seed
MARKS = (0.25, 0.5, 0.75, 0.9)
COLORS = {"sswm": "#eb6834", "gd": "#2a78d6"}
INK, MUTED, RULE = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def load(name, seed):
    """One run's log F curve and snapshots: (config, rows, {step: params})."""
    cfg = runs.check_config(yaml.safe_load((ROOT / "configs/quick" / f"{name}.yaml").read_text()))
    d = ROOT / "runs" / f"{runs.config_hash(cfg)}_seed{seed}"
    if not (d / "manifest.json").exists() or json.loads((d / "manifest.json").read_text())["status"] != "finished":
        return None
    with open(d / "scalars.csv") as f:
        rows = [(int(r["step"]), float(r["log_f"])) for r in csv.DictReader(f)]
    # the final state is not in scalars.csv (logged before each step), so add it under its step number
    result = json.loads((d / "result.json").read_text())
    rows.append((result["steps"], result["final_log_f"]))
    return cfg, d, rows


def snapshot_at(d, rows, st, target):
    """Snapshot whose logged log F is closest to target: (log F, step, params)."""
    value = dict(rows)
    best = None
    for f in (d / "snapshots").glob("*.npz"):
        step = int(np.load(f)["step"])
        if step in value and (best is None or abs(value[step] - target) < abs(best[0] - target)):
            best = (value[step], step, f)
    return best[0], best[1], runs.load_snapshot(best[2], st)


def main():
    """Compare, save and plot."""
    res, curves = [], {}
    for K in (24, 48, 96):
        found = {}
        for m, name in (("sswm", f"d1_sswm_K{K}"), ("gd", f"d1_gd_K{K}")):
            for seed in (0, 100):
                r = load(name, seed)
                if r is not None:
                    found[(m, seed)] = r
        if not found:
            continue
        # float64 so that SSWM and gradient descent networks are compared at the same precision
        st = model.make_structure(json_net(), 3, dtype=torch.float64)
        s = torch.as_tensor(envs.make_signals(K, st.n_signals, 0), dtype=torch.float64)
        held = torch.as_tensor(envs.make_signals(N_HELD, st.n_signals, HELD_SEED), dtype=torch.float64)
        start = np.mean([r[2][0][1] for r in found.values()])
        best = max(max(v for _, v in r[2]) for r in found.values())
        for (m, seed), (cfg, d, rows) in found.items():
            curves[(K, m, seed)] = (rows, start, best)
        snaps = {}
        for mark in (*MARKS, 1.0):
            target = start + mark * (best - start)
            for key, (cfg, d, rows) in found.items():
                lf, step, p = snapshot_at(d, rows, st, target)
                p = {k: v.double() for k, v in p.items()}
                snaps[(mark, key)] = (lf, step, p)
            keys = list(found)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a, b = snaps[(mark, keys[i])], snaps[(mark, keys[j])]
                    kind = "within" if keys[i][0] == keys[j][0] else "between"
                    res.append({"K": K, "p_prime": mark, "pair": [list(map(str, keys[i])), list(map(str, keys[j]))], "kind": kind,
                                "logF": [a[0], b[0]], "target_logF": target, **metrics.compare(a[2], b[2], st, s, held)})
    (OUT / "summaries/pilots").mkdir(parents=True, exist_ok=True)
    (OUT / "summaries/pilots/quick_d1.json").write_text(json.dumps(res, indent=1) + "\n")
    plot(res, curves)


def json_net():
    """D1 network dict."""
    from grnnn import network

    return network.load_network(ROOT / "data/processed/d1")


def plot(res, curves):
    """Top: log F against step for each K. Below: pairwise measures at each p', between vs within."""
    Ks = sorted({k for k, _, _ in curves})
    measures = [("output_heldout", "output difference on new signals (units of τ_g)"), ("tf_correlation", "TF correlation (1 = same TFs)"),
                ("cka", "CKA (1 = same information)"), ("dist_W", "weight distance")]
    fig, axes = plt.subplots(1 + len(measures), len(Ks), figsize=(4.3 * len(Ks) + 0.6, 3 * (1 + len(measures))), squeeze=False, layout="constrained")
    for j, K in enumerate(Ks):
        a = axes[0, j]
        for (k, m, seed), (rows, start, best) in curves.items():
            if k == K:
                x, y = zip(*rows[:: max(1, len(rows) // 400)])
                a.plot(np.array(x) + 1, y, color=COLORS[m], lw=1.6 if seed == 0 else 1.0, alpha=1 if seed == 0 else 0.6, label=m.upper() if seed == 0 else None)
        a.set_xscale("log")
        a.set_title(f"K = {K}", loc="left")
        a.set_xlabel("gradient steps or fixations")
        a.legend(frameon=False)
        if j == 0:
            a.set_ylabel("mean log F")
        for i, (key, label) in enumerate(measures, 1):
            b = axes[i, j]
            for kind, color, marker in (("between", INK, "o"), ("within", "#8d8c86", "s")):
                pts = [(r["p_prime"], r[key]) for r in res if r["K"] == K and r["kind"] == kind]
                if pts:
                    b.scatter(*zip(*pts), color=color, marker=marker, s=26, label=kind)
            b.set_xticks([0.25, 0.5, 0.75, 0.9, 1.0])
            if j == 0:
                b.set_ylabel(label, fontsize=8)
            if i == len(measures):
                b.set_xlabel("relative progress p′")
            if i == 1 and j == 0:
                b.legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(RULE)
        ax.tick_params(color=RULE)
    fig.suptitle("D1 quick pilot: SSWM vs gradient descent (between = different methods, within = same method)", x=0.01, ha="left", fontsize=12)
    fig.savefig(OUT / "figures/quick_d1.png", dpi=150)
    print(OUT / "figures/quick_d1.png")


if __name__ == "__main__":
    main()
