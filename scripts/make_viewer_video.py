"""Video of the unit-signal viewer for the presentation: signals enter the E. coli network one after another.

Draws the picture of results/viewer/index.html (signals on the left, three tiers of regulators, block of output genes)
with matplotlib and writes results/viewer/network_signals.mp4. For each signal in SIGNALS the signal is set to +1 (all
others 0), the change spreads from the signal through the tiers to the outputs, holds, and fades. Optionally (N_MIXED) a
few environments with several signals at once follow (signals drawn at random, +1 or -1 each).

Model and conventions are those of make_viewer.py (reference-centered network, weights = RegulonDB sign): node colors show
the change from the reference state, blue up and orange down, saturating at CAP (natural-log fold change); a connection is
lit when its source changed, blue if it pushes the target up, orange if down.
Usage (from the repository root): python scripts/make_viewer_video.py [--dark] [--fps 30] [--out FILE]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_viewer import reference_params
from grnnn.model import forward, make_structure, regulators_forward
from grnnn.network import load_network

ROOT = Path(__file__).resolve().parents[1]
W, H = 1060, 668           # drawing units of the viewer's canvas
PT = 0.72                  # one drawing unit in points (the figure is W / 100 inches wide)
CAP = 0.35                 # change at which the color saturates
ENTER, HOLD, FADE = 1.6, 1.3, 0.4  # seconds per signal: spread, hold, fade
# signals shown one by one, from a very local one to a global one. Output genes that change by more than 10% when the
# signal is set to +1: allolactose 1, L-arabinose 11, NarL phosphorylation 63, L-arginine 222, Fe2+ 440, cyclic-AMP 687.
SIGNALS = ["allolactose", "L-arabinose", "phosphorylation:NarL", "L-arginine", "Fe2+", "cyclic-AMP"]
N_MIXED, MIXED_SIZE, MIXED_SEED = 0, 8, 1  # optional closing part: environments with several signals at once (0 = none)
THEMES = {"light": dict(panel="#ffffff", ink="#14181f", muted="#5b6472", node="#b9bfc9", node_edge="#2a303a", edge="#8a93a3", up="#1f6fd0", down="#e2591f"),
          "dark": dict(panel="#151a22", ink="#e8ebf0", muted="#98a2b3", node="#3a4250", node_edge="#aab3c2", edge="#566070", up="#5aa2ff", down="#ff8a4d")}


def rgb(h):
    """'#rrggbb' -> array of three floats in [0, 1]."""
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def display(s):
    """Name of a signal as shown in the viewer."""
    if s["kind"] == "sigma":
        return s["name"].replace("sigma:sigma", "σ") + " signal"
    if s["kind"] == "phosphorylation":
        return s["name"].replace("phosphorylation:", "") + " phosphorylation"
    return s["name"]


def segments(x0, y0, x1, y1, n=9):
    """Polylines (len, n, 2) from (x0, y0) to (x1, y1); connections inside one column bow to the right, as in the viewer."""
    t = np.linspace(0, 1, n)[None, :]
    x0, y0, x1, y1 = (np.asarray(v, float)[:, None] for v in (x0, y0, x1, y1))
    same = x0 == x1
    cx, cy = np.where(same, x0 + 5 * np.sqrt(np.abs(y1 - y0)), (x0 + x1) / 2), (y0 + y1) / 2  # control point (midpoint = straight line)
    x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    return np.stack([x, y], -1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dark", action="store_true")
    a.add_argument("--fps", type=int, default=30)
    a.add_argument("--dpi", type=int, default=180)
    a.add_argument("--out", default=str(ROOT / "results/viewer/network_signals.mp4"))
    args = a.parse_args()
    css = THEMES["dark" if args.dark else "light"]
    C = {k: rgb(v) for k, v in css.items()}

    rec = {r["t"]: (r if r["t"] == "meta" else r["d"]) for r in json.loads((ROOT / "results/viewer/network.json").read_text())}
    nodes, signals, R = rec["nodes"], rec["signals"], rec["meta"]["n_reg"]
    N, D, block = len(nodes), len(signals), rec["meta"]["block"]
    nx, ny = np.array([n["x"] for n in nodes]), np.array([n["y"] for n in nodes])
    sx, sy = np.array([s["x"] for s in signals]), np.array([s["y"] for s in signals])
    edges = np.array(rec["edges"]).reshape(-1, 3)      # regulator, target, sign
    sensors = np.array(rec["sensors"]).reshape(-1, 3)  # signal, node, sign
    to_reg = edges[:, 1] < R
    levels = np.array([n["level"] for n in nodes[:R]])
    delay = np.concatenate([0.12 + 0.5 * levels / levels.max(), np.full(N - R, 0.78)])  # when a node's change appears
    radius = np.array([2.2 + 0.42 * np.sqrt(n["targets"]) for n in nodes[:R]])
    is_sigma = np.array([n["kind"] == "sigma" for n in nodes[:R]])
    senses = np.array([n["senses"] for n in nodes[:R]])
    targets = np.array([n["targets"] for n in nodes[:R]])

    # the model, to compute the response to any combination of signals
    net = load_network(ROOT / "data/processed")
    st = make_structure(net, 2, dtype=torch.float64)
    p = reference_params(st)
    zero = torch.zeros(1, D, dtype=torch.float64)
    with torch.no_grad():
        ref = torch.cat([regulators_forward(p, st, zero), forward(p, st, zero)], 1)

    def response(s):
        """Change of every node (regulators, then outputs) for the signal vector s (d,)."""
        s = torch.as_tensor(s, dtype=torch.float64)[None]
        with torch.no_grad():
            return (torch.cat([regulators_forward(p, st, s), forward(p, st, s)], 1) - ref)[0].numpy()

    # scenes: (signal vector, title)
    names = [s["name"] for s in signals]
    scenes = []
    for name in SIGNALS:
        s = np.zeros(D); s[names.index(name)] = 1.0
        scenes.append((s, display(signals[names.index(name)]) + "  +1"))
    rng = np.random.default_rng(MIXED_SEED)
    for _ in range(N_MIXED):
        s = np.zeros(D); s[rng.choice(D, MIXED_SIZE, replace=False)] = rng.choice([-1.0, 1.0], MIXED_SIZE)
        scenes.append((s, f"an environment: {MIXED_SIZE} signals at once"))

    # ---- figure: one axis filling the frame, in the viewer's drawing units (y down)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=args.dpi, facecolor=css["panel"])
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(H, 0)); ax.axis("off")
    font = dict(family="DejaVu Sans")
    seg_out = segments(nx[edges[~to_reg, 0]], ny[edges[~to_reg, 0]], nx[edges[~to_reg, 1]], ny[edges[~to_reg, 1]])
    seg_reg = segments(nx[edges[to_reg, 0]], ny[edges[to_reg, 0]], nx[edges[to_reg, 1]], ny[edges[to_reg, 1]])
    seg_sen = segments(sx[sensors[:, 0]], sy[sensors[:, 0]], nx[sensors[:, 1]], ny[sensors[:, 1]])
    # static wiring, faint
    ax.add_collection(LineCollection(seg_out, colors=[(*C["edge"], 0.07)], linewidths=0.5 * PT, zorder=1))
    ax.add_collection(LineCollection(np.concatenate([seg_reg, seg_sen]), colors=[(*C["edge"], 0.3)], linewidths=0.5 * PT, zorder=1))
    # column headings and the names of the large groups of outputs
    tiers = [sum(n["tier"] == t for n in nodes[:R]) for t in range(3)]
    head = dict(color=css["muted"], ha="center", va="baseline", **font)
    ax.text(sx[0], 14, f"{D} signals", fontsize=11 * PT, fontweight=500, **head)
    for t, (name, sub) in enumerate((("top tier", "no regulator upstream"), ("middle tier", "regulated, regulate regulators"), ("bottom tier", "regulate only outputs"))):
        ax.text(rec["meta"]["tier_x"][t], 14, f"{name} ({tiers[t]})", fontsize=11 * PT, fontweight=500, **head)
        ax.text(rec["meta"]["tier_x"][t], 26, sub, fontsize=10 * PT, **head)
    ax.text(block["x"] + block["cols"] * block["cell"] / 2, 14, f"{N - R} output genes", fontsize=11 * PT, fontweight=500, **head)
    xr = block["x"] + block["cols"] * block["cell"] + 5
    for g in rec["groups"]:
        if g["n"] >= 40:
            ax.plot([xr, xr], [g["y0"] - 3, g["y1"] + 3], color=css["muted"], lw=1 * PT)
            ax.text(xr + 5, (g["y0"] + g["y1"]) / 2 + 3, g["name"].replace("sigma", "σ"), fontsize=10 * PT, color=css["muted"], ha="left", va="baseline", **font)
    # artists that change with the scene
    lit_out = LineCollection(seg_out, linewidths=0.6 * PT, zorder=2); ax.add_collection(lit_out)
    lit_reg = LineCollection(seg_reg, linewidths=1.1 * PT, zorder=3); ax.add_collection(lit_reg)
    lit_sen = LineCollection(seg_sen, linewidths=1.4 * PT, zorder=3); ax.add_collection(lit_sen)
    cell = block["cell"] - 1.6
    outs = ax.scatter(nx[R:], ny[R:], s=(cell * PT) ** 2, marker="s", linewidths=0, zorder=4)
    sig_dots = ax.scatter(sx, sy, marker="s", linewidths=0, zorder=5)
    reg_o = ax.scatter(nx[:R][~is_sigma], ny[:R][~is_sigma], s=(2 * radius[~is_sigma] * PT) ** 2, marker="o", linewidths=0.9 * PT, zorder=6)
    reg_d = ax.scatter(nx[:R][is_sigma], ny[:R][is_sigma], s=(1.9 * radius[is_sigma] * PT) ** 2, marker="D", linewidths=0.9 * PT, zorder=6)
    title = ax.text(sx[0] + 9, 0, "", fontsize=11 * PT, fontweight=600, color=css["ink"], ha="left", va="baseline", zorder=8, **font)
    labels = [ax.text(0, 0, "", fontsize=10 * PT, color=css["ink"], ha="right", va="center", zorder=7, visible=False, **font,
                      bbox=dict(boxstyle="square,pad=0.15", fc=css["panel"], ec="none", alpha=0.8)) for _ in range(12)]

    def shade(v, reveal):
        """Colors (len, 3): the neutral node color blended toward up (v > 0) or down by |v| / CAP and the reveal factor."""
        t = (np.minimum(1, np.abs(v) / CAP) ** 0.7 * reveal)[:, None]
        return C["node"] + (np.where((v >= 0)[:, None], C["up"], C["down"]) - C["node"]) * t

    def frame(s, v, text, t, fade):
        """Draw one scene (signal vector s, node changes v) at reveal time t in [0, 1], scaled by fade in [0, 1]."""
        reveal = np.clip((t * 1.1 - delay) / 0.22, 0, 1) * fade
        push = edges[:, 2] * v[edges[:, 0]]
        strength = np.minimum(1, np.abs(push) / CAP) * reveal[edges[:, 0]] * (np.abs(push) > 0.004)
        for coll, sel, amax in ((lit_out, ~to_reg, 0.55), (lit_reg, to_reg, 0.9)):
            col = np.where((push[sel] > 0)[:, None], C["up"], C["down"])
            coll.set_color(np.concatenate([col, (amax * strength[sel])[:, None]], 1))
        on = s[sensors[:, 0]] != 0
        col = np.where((sensors[:, 2] * s[sensors[:, 0]] > 0)[:, None], C["up"], C["down"])
        lit_sen.set_color(np.concatenate([col, (on * min(1, t * 8) * fade)[:, None]], 1))
        outs.set_facecolor(shade(v[R:], reveal[R:]))
        active = s != 0
        sig_dots.set_sizes(np.where(active, (9 * PT) ** 2, (3.6 * PT) ** 2))
        sig_dots.set_facecolor(np.where(active[:, None], C["node"] + (np.where((s > 0)[:, None], C["up"], C["down"]) - C["node"]) * fade, C["node"]))
        changed = np.abs(v[:R]) > 0.004
        face = np.where(changed[:, None], shade(v[:R], reveal[:R]), np.where(senses[:, None], C["node"], C["panel"]))
        edge = np.concatenate([np.tile(C["node_edge"], (R, 1)), np.where(changed, 1.0, 0.45)[:, None]], 1)
        for coll, sel in ((reg_o, ~is_sigma), (reg_d, is_sigma)):
            coll.set_facecolor(face[sel]); coll.set_edgecolor(edge[sel])
        k = int(np.argmax(active))  # the title sits at the (first) active signal
        title.set_text(text); title.set_position((sx[k] + 9, sy[k] - 7) if active.sum() == 1 else (sx[0] + 9, 46)); title.set_alpha(fade)
        top = [i for i in np.argsort(-targets) if abs(v[i]) > 0.05 and targets[i] >= 12][:12]
        for lab, i in zip(labels, top + [None] * (12 - len(top))):
            show = i is not None and reveal[i] >= 0.5
            lab.set_visible(bool(show))
            if show:
                lab.set_text(nodes[i]["name"].replace("sigma", "σ")); lab.set_position((nx[i] - radius[i] - 4, ny[i]))

    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    n_enter, n_hold, n_fade = (round(x * args.fps) for x in (ENTER, HOLD, FADE))
    with writer.saving(fig, args.out, dpi=args.dpi):
        for s, text in scenes:
            v = response(s)
            for j in range(n_enter):
                frame(s, v, text, (j + 1) / n_enter, 1.0); writer.grab_frame(facecolor=css["panel"])
            for _ in range(n_hold):
                writer.grab_frame(facecolor=css["panel"])
            for j in range(n_fade):
                frame(s, v, text, 1.0, 1 - (j + 1) / n_fade); writer.grab_frame(facecolor=css["panel"])
    seconds = len(scenes) * (ENTER + HOLD + FADE)
    print(f"wrote {args.out}: {len(scenes)} scenes, {seconds:.0f} s at {args.fps} frames per second")


if __name__ == "__main__":
    main()
