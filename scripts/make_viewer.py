"""Data for the interactive unit-signal viewer (results/viewer/index.html).

Writes results/viewer/network.json: the three-tier layout of the network and the response of
every node to each signal set to +1 or -1 on its own (all other signals 0).

Convention (proposed 2026-11-25, not yet in SPEC.md): weights = RegulonDB sign, and every
binding threshold sits at its regulator's level in the reference state s = 0, so that in the
reference state every promoter is at half maximum and every sensor is half active. Responses
are changes from the reference state: a_hat for regulators, x_hat for output nodes (natural-log
fold changes). In the code this is the model of SPEC section 5 with c = 1 and biases
b_i = -sum_j w_ij a_j(s = 0).
"""

import json
from pathlib import Path

import numpy as np
import torch

from grnnn.model import forward, init_params, make_structure, regulators_forward
from grnnn.network import load_network
from make_network_figure import HEIGHT, regulator_tiers, tier_layout

ROOT = Path(__file__).resolve().parents[1]
OUT_COLS, CELL = 24, 8.0  # output block of the viewer: columns, and cell size in drawing units
X_SIGNAL, X_TIERS, X_BLOCK = 40.0, (250.0, 460.0, 670.0), 770.0  # column positions, drawing units
TOP, DRAW_HEIGHT = 34.0, 616.0  # y of the top row and height of the columns, drawing units


def reference_params(st):
    """Parameters of the reference-centered network: weights = sign, h = 0 for every node at s = 0.

    The regulators are evaluated layer by layer, so each layer's biases can be set from the
    reference values of the layers before it. Returns the parameter dict of model.init_params.
    """
    p = init_params(st, 1.0)
    zero = torch.zeros(1, st.n_signals, dtype=p["W"].dtype)
    for _ in st.layers:  # after pass n the first n layers are at their reference values
        a_ref = regulators_forward(p, st, zero)[0]
        p["b"] = -(p["W"] * st.mask) @ a_ref
    h = (p["W"] * st.mask) @ regulators_forward(p, st, zero)[0] + p["b"]
    if not torch.allclose(h, torch.zeros_like(h), atol=1e-12):
        raise RuntimeError("reference state is not at h = 0")
    return p


def responses(p, st, amplitude):
    """Change of every node when one signal is set to `amplitude`: (d, N), regulators then outputs."""
    zero = torch.zeros(1, st.n_signals, dtype=p["W"].dtype)
    s = amplitude * torch.eye(st.n_signals, dtype=p["W"].dtype)
    regs = regulators_forward(p, st, s) - regulators_forward(p, st, zero)
    outs = forward(p, st, s) - forward(p, st, zero)
    return torch.cat([regs, outs], dim=1).numpy()


def sparse(row):
    """Nonzero entries of one response row as [index, value, index, value, ...], 4 decimals."""
    idx = np.flatnonzero(np.abs(row) > 5e-5)
    return [v for i in idx for v in (int(i), round(float(row[i]), 4))]


def main():
    """Build and write network.json (one record per line)."""
    net = load_network(ROOT / "data/processed")
    st = make_structure(net, 2, dtype=torch.float64)
    nodes, R, N = net["nodes"], st.n_reg, st.n_reg + st.n_out
    xy, xy_sig, main_reg = tier_layout(net)
    tier = regulator_tiers(net)
    to_y = lambda y: TOP + DRAW_HEIGHT * (1 - y / HEIGHT)  # the figure's y points up, the canvas's down
    x = np.zeros(N)
    y = to_y(xy[:, 1])
    x[:R] = np.array(X_TIERS)[tier]
    order = R + np.lexsort((xy[R:, 0], -xy[R:, 1]))  # outputs in reading order of the figure's block
    cell = np.arange(len(order))
    x[order] = X_BLOCK + CELL * (cell % OUT_COLS) + CELL / 2
    y[order] = TOP + CELL * (cell // OUT_COLS) + CELL / 2
    out_degree = (net["sign"] != 0).sum(axis=0)
    sensing = (net["sensor_sign"] != 0).any(axis=1)
    node_records = [
        {"name": r["name"], "kind": r["kind"], "genes": r["genes"], "level": int(r["level"]),
         "tier": int(tier[i]) if i < R else 3, "x": round(float(x[i]), 1), "y": round(float(y[i]), 1),
         "targets": int(out_degree[i]) if i < R else 0, "senses": bool(sensing[i])}
        for i, r in nodes.iterrows()
    ]
    signal_records = [
        {"name": r["name"], "kind": r["kind"], "members": r["members"], "x": X_SIGNAL,
         "y": round(float(to_y(xy_sig[k, 1])), 1)}
        for k, r in net["signals"].iterrows()
    ]
    # groups of outputs sharing a main regulator (the one with the most targets), for labels
    groups = []
    for j in np.unique(main_reg):
        rows = y[R:][main_reg == j]
        groups.append({"name": nodes["name"][j], "n": int((main_reg == j).sum()),
                       "y0": round(float(rows.min()), 1), "y1": round(float(rows.max()), 1)})
    p = reference_params(st)
    e, s = net["edges"], net["sensors"]
    records = [
        {"t": "meta", "block": {"x": X_BLOCK, "cols": OUT_COLS, "cell": CELL}, "n_reg": R,
         "tier_x": list(X_TIERS), "release": net["meta"]["regulondb_release"]},
        {"t": "nodes", "d": node_records},
        {"t": "signals", "d": signal_records},
        {"t": "groups", "d": groups},
        # flat triples: regulator index, target index, sign
        {"t": "edges", "d": np.stack([e["regulator_index"], e["target_index"], e["sign"]], 1).ravel().tolist()},
        # flat triples: signal index, node index, sign
        {"t": "sensors", "d": np.stack([s["signal_index"], s["node_index"], s["sign"]], 1).ravel().tolist()},
        {"t": "plus", "d": [sparse(row) for row in responses(p, st, 1.0)]},
        {"t": "minus", "d": [sparse(row) for row in responses(p, st, -1.0)]},
    ]
    out = ROOT / "results/viewer/network.json"
    out.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n]\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
