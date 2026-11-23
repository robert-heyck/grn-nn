"""Figure of the initial network and how it was curated (SPEC section 4).

Reads data/processed/ (and data/raw/ for the curation counts); writes
results/figures/network_overview.png and .pdf. See docs/CURATION.md for the text.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from grnnn.network import load_network, load_raw, read_regulondb

ROOT = Path(__file__).resolve().parents[1]
# Colors: blue = activating, orange = repressing (colorblind-safe pair); grays elsewhere.
BLUE, ORANGE, INK, MUTED, RULE, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d3", "#ffffff"
SIGN_COLOR = {1: BLUE, -1: ORANGE}


def layout(nodes, out_degree):
    """Positions (N, 2): x = level; regulators stacked above y = 0, outputs tiled below."""
    xy = np.zeros((len(nodes), 2))
    for level, group in nodes.groupby("level"):
        # regulators: most targets closest to the outputs; taller columns zigzag for room
        regs = group[group["kind"] != "output"].sort_values("name")
        regs = regs.iloc[np.argsort(-out_degree[regs["index"].to_numpy()], kind="stable")]
        n_rows = 24  # rows before a column wraps
        for k, i in enumerate(regs["index"]):
            radius = 0.31 + 0.028 * np.sqrt(out_degree[i])  # hubs need more vertical room
            # wrapped columns start higher, clear of the hub at the bottom of the first
            y = (1.6 if k == 0 else 3.4) if k % n_rows == 0 else y + previous + radius
            previous = radius
            xy[i] = level + 0.24 * (k // n_rows) - 0.24 * ((len(regs) - 1) // n_rows) / 2, y
        outs = group[group["kind"] == "output"]["index"].to_numpy()
        for k, i in enumerate(outs):
            xy[i] = level - 0.36 + 0.09 * (k % 9), -1.2 - 0.24 * (k // 9)
    return xy


def draw_network(ax, net):
    """Panel a: every node and edge, levels from left to right."""
    nodes, edges = net["nodes"], net["edges"]
    kind = nodes["kind"].to_numpy()
    out_degree = (net["sign"] != 0).sum(axis=0)  # targets per regulator (columns are sources)
    xy = layout(nodes, out_degree)
    to_output = kind[edges["target_index"]] == "output"
    for mask, width, alpha in ((to_output, 0.25, 0.07), (~to_output, 0.6, 0.45)):
        e = edges[mask]
        segments = np.stack([xy[e["regulator_index"]], xy[e["target_index"]]], axis=1)
        ax.add_collection(LineCollection(segments, colors=[SIGN_COLOR[s] for s in e["sign"]],
                                         linewidths=width, alpha=alpha, zorder=1, rasterized=True))
    sensing = (net["sensor_sign"] != 0).any(axis=1)
    size = 14 + 1.1 * out_degree
    out = kind == "output"
    ax.scatter(*xy[out].T, s=2.2, c="#8d8c86", linewidths=0, zorder=2, rasterized=True)
    # filled = senses a signal, open = does not; circle = TF, diamond = sigma factor
    for k, marker in (("tf", "o"), ("sigma", "D")):
        for flag, face in ((True, INK), (False, SURFACE)):
            m = (kind == k) & (sensing == flag)
            ax.scatter(*xy[m].T, s=size[m], marker=marker, facecolors=face, edgecolors=INK, linewidths=0.7, zorder=3)
    for i in np.argsort(-out_degree)[:8]:  # name the largest hubs only
        name = nodes["name"][i].replace("sigma", "σ")
        # below hubs in the bottom row, to the right of hubs stacked above them
        bottom, gap = xy[i, 1] < 1.7, 4 + np.sqrt(size[i]) / 2
        ax.annotate(name, xy[i], xytext=(0, -gap) if bottom else (gap, 0), textcoords="offset points",
                    ha="center" if bottom else "left", va="top" if bottom else "center", fontsize=7, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_xlim(-0.8, nodes["level"].max() + 0.8)
    ax.set_ylim(xy[:, 1].min() - 1, xy[:, 1].max() + 1.2)
    ax.set_yticks([(1.2 + xy[:, 1].max()) / 2, (xy[out, 1].min() - 1.2) / 2])
    ax.set_yticklabels(["Regulators", "Output nodes"], rotation=90, va="center", fontsize=9)
    ax.tick_params(length=0)
    ax.set_xticks(range(0, nodes["level"].max() + 1, 2))
    ax.set_xlabel("Level (longest path from a node without regulators)")
    ax.spines[:].set_visible(False)
    dot = lambda m, face, label: Line2D([], [], marker=m, ls="", mfc=face, mec=INK, ms=6, label=label)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="activating"),
                       Line2D([], [], color=ORANGE, lw=1.6, label="repressing"),
                       dot("o", SURFACE, "TF"), dot("D", SURFACE, "sigma factor"),
                       dot("s", INK, "filled: senses a signal"),
                       Line2D([], [], marker="o", ls="", mfc="#8d8c86", mec="none", ms=3, label="output node")],
              loc="upper right", ncol=3, frameon=False, fontsize=8)
    m = net["meta"]
    ax.set_title(f"a  Initial network: {m['n_tf']} TFs, {m['n_sigma']} sigma factors, {m['n_out']:,} output nodes, "
                 f"{m['n_edges']:,} edges, {m['n_signals']} signals", loc="left", fontsize=11)


def bars(ax, labels, values, title):
    """Horizontal bars with the value at each end (curation steps, top to bottom)."""
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, height=0.45, color=BLUE)
    ax.set_ylim(len(values) - 5.6, len(values) - 0.4)  # room for 5 rows, so panels share a bar thickness
    for yi, v in zip(y, values):
        ax.text(v + max(values) * 0.02, yi, f"{v:,}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)


def tidy(ax):
    """Hairline axes, no top/right frame."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(color=RULE, labelsize=8)


def main():
    """Build and save the figure."""
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE})
    net, raw = load_network(ROOT / "data/processed"), load_raw(ROOT / "data/raw")
    m = net["meta"]
    fig = plt.figure(figsize=(13, 10.5), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[2.3, 1])
    draw_network(fig.add_subplot(grid[0, :]), net)

    signed = sum(len(v) for v in raw.inputs.values())  # gene-level interactions with a sign
    loops, cycles = m["n_self_loops_removed"], m["n_cycle_edges_removed"]
    final = m["n_edges"]
    bars(fig.add_subplot(grid[1, 0]),
         ["All genes", "Regulated outputs", "After merging"],
         [len(read_regulondb(ROOT / "data/raw/GeneProductSet.tsv")), m["n_output_genes_before_merging"], m["n_out"]], "b  Genes to output nodes")
    bars(fig.add_subplot(grid[1, 1]),
         ["TF and σ edges", "With a sign", "After node merging", "No self-loops", "No cycles"],
         [signed + m["n_unsigned_edges_dropped"], signed, final + loops + cycles, final + cycles, final],
         "c  Regulatory edges")

    ax = fig.add_subplot(grid[1, 2])
    k = {int(a): b for a, b in m["output_in_degree"].items()}
    ax.bar(list(k), list(k.values()), width=0.75, color=BLUE)
    ax.set_xlabel("Regulators per output node")
    ax.set_ylabel("Output nodes")
    ax.set_xticks(range(1, max(k) + 1, 4))
    ax.set_title("d  Output in-degree", loc="left", fontsize=10)
    tidy(ax)

    ax = fig.add_subplot(grid[1, 3])
    n_reg = m["n_tf"] + m["n_sigma"]
    targets = np.sort((net["sign"] != 0).sum(axis=0)[:n_reg])[::-1]  # regulators come first
    targets = targets[targets > 0]  # log axis
    ax.loglog(np.arange(1, len(targets) + 1), targets, color=BLUE, lw=2)
    ax.set_xlabel("Regulator rank")
    ax.set_ylabel("Targets")
    ax.set_title("e  Targets per regulator", loc="left", fontsize=10)
    tidy(ax)

    out = ROOT / "results/figures"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"network_overview.{ext}", dpi=250)


if __name__ == "__main__":
    main()
