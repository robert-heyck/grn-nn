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


OUT_COLS = 12  # columns of the output block; 1,833 outputs give 153 rows
HEIGHT = 153.0  # height of the drawing in rows of the output block


def column(order, spacing_max=2.6):
    """y positions (len(order),) for one column: evenly spaced, centered on HEIGHT / 2.

    order: indices sorted top to bottom. Short columns use spacing_max, long ones fill HEIGHT.
    Returns an array y with y[k] the position of order[k].
    """
    n = len(order)
    spacing = min(spacing_max, HEIGHT / n)
    return HEIGHT / 2 + spacing * ((n - 1) / 2 - np.arange(n))


def feedforward_layout(net, sweeps=30):
    """Positions for a left-to-right feedforward drawing of the network.

    x: signals at 0; regulators at 1 + level (level = longest path from a node without
    regulators, SPEC section 4); output nodes in a block of OUT_COLS columns on the right.
    y: within each column, nodes are ordered by the mean y of everything they are connected
    to (repeated `sweeps` times), which shortens edges and reduces crossings. Outputs fill
    the block row by row in that order, so an output sits near the height of its regulators.

    Args: net: result of network.load_network.
    Returns: (xy_nodes (N, 2), xy_signals (d, 2)), in the order of nodes.tsv and signals.tsv.
    """
    nodes, edges, sensors = net["nodes"], net["edges"], net["sensors"]
    N, d = len(nodes), len(net["signals"])
    level = nodes["level"].to_numpy()
    is_out = (nodes["kind"] == "output").to_numpy()
    R = int((~is_out).sum())
    # One undirected adjacency over nodes (0..N-1) and signals (N..N+d-1).
    src = np.concatenate([edges["regulator_index"], N + sensors["signal_index"]])
    dst = np.concatenate([edges["target_index"], sensors["node_index"]])
    adj = np.zeros((N + d, N + d))
    adj[src, dst] = adj[dst, src] = 1
    degree = np.maximum(adj.sum(1), 1)
    # Columns: the signals, each regulator level, the outputs (one group, laid out in rows).
    groups = [np.arange(N, N + d)] + [np.flatnonzero(~is_out & (level == v)) for v in range(level[:R].max() + 1)]
    outs = np.flatnonzero(is_out)
    y = np.full(N + d, HEIGHT / 2)
    rng = np.random.default_rng(0)  # only breaks ties in the first sweep
    y += rng.uniform(-1, 1, N + d)
    for _ in range(sweeps):
        for g in groups:
            g = g[np.argsort(-(adj[g] @ y) / degree[g], kind="stable")]  # highest mean neighbor first
            y[g] = column(g)
        outs = outs[np.argsort(-(adj[outs] @ y) / degree[outs], kind="stable")]
        y[outs] = HEIGHT - 0.5 - np.arange(len(outs)) // OUT_COLS  # row by row from the top
    x = np.zeros(N + d)
    x[:R] = 1 + level[:R]
    x[outs] = level[:R].max() + 3 + 0.13 * (np.arange(len(outs)) % OUT_COLS)
    xy = np.stack([x, y], axis=1)
    return xy[:N], xy[N:]


TIER_NAMES = ("top tier ({})\nno regulator upstream", "middle tier ({})\nregulated, regulate regulators",
              "bottom tier ({})\nregulate only outputs")


def regulator_tiers(net):
    """Tier of every regulator (R,): 0 top, 1 middle, 2 bottom.

    Top = no regulator acts on it. Bottom = regulated, and acts on output nodes only (or on
    nothing). Middle = regulated and acts on at least one regulator. This is the three-tier
    hierarchy of Yu & Gerstein (PNAS 2006). It is used for drawing only: the model keeps the
    22 longest-path levels (SPEC section 4), the fewest layers with every edge pointing forward.
    """
    R = int((net["nodes"]["kind"] != "output").sum())
    among = net["sign"][:R, :R] != 0  # among[i, j]: regulator j acts on regulator i
    regulated, regulates = among.any(axis=1), among.any(axis=0)
    return np.where(~regulated, 0, np.where(regulates, 1, 2))


def tier_layout(net, sweeps=30, gap=5.0):
    """Positions for the three-tier drawing: signals, top, middle, bottom, output block.

    Columns are `gap` apart. Top and bottom columns are ordered by the mean y of their
    neighbors. The middle column is ordered by longest-path level, so every edge inside it
    points downward. Outputs are grouped by their regulator with the most targets ("main
    regulator"), groups ordered by that regulator's height, and fill the block row by row.

    Returns: (xy_nodes (N, 2), xy_signals (d, 2), main (G,) main regulator index of each output).
    """
    nodes, edges, sensors = net["nodes"], net["edges"], net["sensors"]
    N, d = len(nodes), len(net["signals"])
    level = nodes["level"].to_numpy()
    is_out = (nodes["kind"] == "output").to_numpy()
    R = int((~is_out).sum())
    tier = regulator_tiers(net)
    src = np.concatenate([edges["regulator_index"], N + sensors["signal_index"]])
    dst = np.concatenate([edges["target_index"], sensors["node_index"]])
    adj = np.zeros((N + d, N + d))
    adj[src, dst] = adj[dst, src] = 1
    degree = np.maximum(adj.sum(1), 1)
    out_degree = (net["sign"] != 0).sum(axis=0)
    # main regulator of each output: the one with the most targets (ties: lowest index)
    main = np.array([max(np.flatnonzero(row), key=lambda j: (out_degree[j], -j)) for row in net["sign"][R:, :R]])
    outs = np.arange(R, N)
    y = HEIGHT / 2 + np.random.default_rng(0).uniform(-1, 1, N + d)  # random start only breaks ties
    for _ in range(sweeps):
        mean = (adj @ y) / degree
        for g in (np.arange(N, N + d), np.flatnonzero(tier == 0), np.flatnonzero(tier == 2)):
            g = g[np.argsort(-mean[g], kind="stable")]
            y[g] = column(g)
        g = np.flatnonzero(tier == 1)
        g = g[np.lexsort((-mean[g], level[g]))]  # by level, then by mean neighbor height
        y[g] = column(g)
        # outputs: by main regulator's height, then that regulator, then own mean neighbor height
        order = np.lexsort((-mean[outs], main, -y[main]))
        y[outs[order]] = HEIGHT - 0.5 - np.arange(len(outs)) // OUT_COLS
    x = np.zeros(N + d)
    x[:R] = gap * (1 + tier)
    x[outs[order]] = gap * 4 + 0.13 * gap / 2.5 * (np.arange(len(outs)) % OUT_COLS)
    xy = np.stack([x, y], axis=1)
    return xy[:N], xy[N:], main


def edge_paths(start, end, bow=0.16, n=16):
    """Polylines (E, n, 2) from start (E, 2) to end (E, 2).

    Edges between columns are straight. Edges inside one column (equal x) bow to the right,
    by `bow` times the square root of their length, so they can be seen.
    """
    t = np.linspace(0, 1, n)[None, :, None]
    line = start[:, None, :] * (1 - t) + end[:, None, :] * t
    same = np.isclose(start[:, 0], end[:, 0])
    reach = bow * np.sqrt(np.abs(end[:, 1] - start[:, 1])) * same
    line[:, :, 0] += (4 * t * (1 - t))[..., 0] * reach[:, None]
    return line


def draw_network(ax, net, n_labels=10, tiers=False):
    """Panel a: the network as a feedforward diagram, signals left, output nodes right.

    tiers=False: one column per longest-path level (22). tiers=True: three columns (regulator_tiers).
    """
    nodes, edges, sensors = net["nodes"], net["edges"], net["sensors"]
    kind = nodes["kind"].to_numpy()
    out = kind == "output"
    R = int((~out).sum())
    out_degree = (net["sign"] != 0).sum(axis=0)  # targets per regulator (columns are sources)
    if tiers:
        xy, xy_sig, main = tier_layout(net)
    else:
        xy, xy_sig = feedforward_layout(net)
    to_output = out[edges["target_index"]]
    # Edges to outputs are many and faint; edges among regulators and from signals are few and clear.
    for e, start, width, alpha in ((edges[to_output], xy[edges[to_output]["regulator_index"]], 0.25, 0.08),
                                   (edges[~to_output], xy[edges[~to_output]["regulator_index"]], 0.6, 0.5),
                                   (sensors, xy_sig[sensors["signal_index"]], 0.6, 0.5)):
        end = xy[e["target_index"] if "target_index" in e else e["node_index"]]
        ax.add_collection(LineCollection(edge_paths(start, end), colors=[SIGN_COLOR[s] for s in e["sign"]],
                                         linewidths=width, alpha=alpha, zorder=1, rasterized=True))
    sensing = (net["sensor_sign"] != 0).any(axis=1)
    size = 10 + 0.9 * out_degree
    ax.scatter(*xy_sig.T, s=5, marker="s", c=MUTED, linewidths=0, zorder=3)
    ax.scatter(*xy[out].T, s=3.2, c="#8d8c86", linewidths=0, zorder=2, rasterized=True)
    # filled = senses a signal, open = does not; circle = TF, diamond = sigma factor
    for k, marker in (("tf", "o"), ("sigma", "D")):
        for flag, face in ((True, INK), (False, SURFACE)):
            m = (kind == k) & (sensing == flag)
            ax.scatter(*xy[m].T, s=size[m], marker=marker, facecolors=face, edgecolors=INK, linewidths=0.6, zorder=3)
    hubs = np.argsort(-out_degree)[:n_labels]  # name the largest hubs only
    label = lambda i: nodes["name"][i].replace("sigma", "σ")
    box = dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.85)
    for i in hubs:
        if tiers:  # columns are far apart: name to the left of the node
            ax.annotate(label(i), xy[i], xytext=(-4 - np.sqrt(size[i]) / 2, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=7, color=INK, zorder=4, bbox=box)
            continue
        # label above the node, or below it if another named hub sits higher in the same layer
        below = any(xy[j, 0] == xy[i, 0] and xy[j, 1] > xy[i, 1] for j in hubs)
        gap = 3 + np.sqrt(size[i]) / 2
        ax.annotate(label(i), xy[i], xytext=(0, -gap if below else gap), textcoords="offset points", ha="center",
                    va="top" if below else "bottom", fontsize=7, color=INK, zorder=4, bbox=box)
    m, n_levels = net["meta"], int(nodes["level"][~out].max()) + 1
    x_out = xy[out, 0]
    top = HEIGHT + 4
    heads = [(0, f"{m['n_signals']} signals"), ((x_out.min() + x_out.max()) / 2, f"{m['n_out']:,} output nodes")]
    if tiers:
        tier = regulator_tiers(net)
        heads += [(xy[:R][tier == t, 0][0], TIER_NAMES[t].format((tier == t).sum())) for t in range(3)]
        # name the output groups of the largest main regulators, at the right of the block
        for j in np.flatnonzero(np.bincount(main, minlength=R) >= 40):
            ys = xy[R:][main == j, 1]
            ax.plot([x_out.max() + 0.25] * 2, [ys.min(), ys.max()], color=MUTED, lw=0.8, solid_capstyle="butt")
            ax.text(x_out.max() + 0.4, ys.mean(), label(j), fontsize=7, va="center", color=INK)
        ax.set_xticks([])
    else:
        heads.append(((1 + n_levels) / 2, f"{m['n_tf']} TFs and {m['n_sigma']} sigma factors in {n_levels} layers"))
        ax.set_xticks(range(1, n_levels + 1), range(1, n_levels + 1), fontsize=7)
        ax.set_xlabel("Regulator layer", x=(1 + n_levels / 2) / (x_out.max() + 1.4))
    for x, text in heads:
        ax.text(x, top, text, ha="center", va="bottom", fontsize=8 if tiers else 9, color=MUTED)
    ax.set_xlim(-0.8, x_out.max() + (1.6 if tiers else 0.6))
    ax.set_ylim(-2, HEIGHT + 10)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    dot = lambda mk, face, label, ms=6: Line2D([], [], marker=mk, ls="", mfc=face, mec=INK, ms=ms, label=label)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="activating"),
                       Line2D([], [], color=ORANGE, lw=1.6, label="repressing"),
                       Line2D([], [], marker="s", ls="", mfc=MUTED, mec="none", ms=4, label="signal"),
                       dot("o", INK, "TF, senses a signal"), dot("o", SURFACE, "TF, no signal"),
                       dot("D", INK, "sigma factor"),
                       Line2D([], [], marker="o", ls="", mfc="#8d8c86", mec="none", ms=3, label="output node")],
              loc="lower center", bbox_to_anchor=(0.45, -0.13 if not tiers else -0.07), ncol=7, frameon=False,
              fontsize=8, columnspacing=1.4)
    ax.set_title("Initial network, regulators in three tiers" if tiers else "a  Initial network", loc="left", fontsize=11)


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
    fig = plt.figure(figsize=(13, 12.5), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[3.2, 1])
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

    # the same network with the regulators grouped into three tiers (draft, for comparison)
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    draw_network(ax, net, tiers=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"network_tiers.{ext}", dpi=250)


if __name__ == "__main__":
    main()
