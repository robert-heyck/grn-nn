"""Build the E. coli regulatory network from RegulonDB (SPEC section 4).

The result is a directed acyclic graph of regulators (TFs and alternative sigma
factors) and output nodes (single genes or merged groups), in topological order.
Sensor links (which signal acts on which node) come from data/curated/sensor_table.tsv.

Weight convention used everywhere: matrix[i, j] = effect of regulator j on node i.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

# RegulonDB sigma factor name -> gene encoding it. sigma70 is implicit (SPEC section 4).
SIGMA_GENES = {
    "sigma54": "rpoN",
    "sigma38": "rpoS",
    "sigma32": "rpoH",
    "sigma28": "fliA",
    "sigma24": "rpoE",
    "sigma19": "fecI",
}
IMPLICIT_SIGMA, IMPLICIT_SIGMA_GENE = "sigma70", "rpoD"
# TFSet entries that are really one of the sigma factors above.
TF_ALIASES = {"RpoN": "sigma54"}

SIGNS = {"+", "-", "-+"}  # activation, repression, dual
CONFIDENCES = {"C", "S", "W", "?"}  # confirmed, strong, weak, unknown
WEAK = {"W", "?"}  # "?" counts as weak (SPEC section 4)
DUAL_SIGN_OFFSET, D1_OFFSET = 0, 8  # random stream offsets, CLAUDE.md


def read_regulondb(path: Path) -> pd.DataFrame:
    """Read one raw RegulonDB table (SPEC section 4).

    Args: path: a .tsv file whose license/comment lines start with '#'.
    Returns: DataFrame of strings, columns without RegulonDB's "1)" prefixes; empty
        fields are ''. Raises ValueError if a row is wider than the header.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [l.split("\t") for l in lines if l.strip() and not l.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"{path}: no data rows")
    header = [c.split(")", 1)[-1].strip() for c in rows[0]]  # "1)id" -> "id"
    data = []
    for row in rows[1:]:
        if len(row) > len(header):
            raise ValueError(f"{path}: row has {len(row)} fields, header has {len(header)}: {row[:3]}")
        # RegulonDB sometimes omits trailing empty fields
        data.append([v.strip() for v in row] + [""] * (len(header) - len(row)))
    return pd.DataFrame(data, columns=header, dtype=str)


@dataclass
class RawInteractions:
    """Parsed, filtered RegulonDB content (SPEC section 4).

    tf_genes: TF name -> tuple of genes encoding it (RpoN excluded, it is sigma54).
    inputs: gene -> {regulator name: (sign in SIGNS, confidence in CONFIDENCES)}.
    genes: all gene names. operon_of: gene -> operon id.
    n_unsigned: number of TF edges dropped for lacking a sign.
    """

    tf_genes: dict
    inputs: dict
    genes: list
    operon_of: dict
    n_unsigned: int


def load_raw(raw_dir: Path) -> RawInteractions:
    """Load TF edges, sigma factor edges, genes and operons (SPEC section 4).

    Args: raw_dir: folder with the RegulonDB .tsv files.
    Returns: RawInteractions. Raises ValueError on unknown symbols or ambiguous genes.
    """
    raw_dir = Path(raw_dir)
    tfs = read_regulondb(raw_dir / "TFSet.tsv")
    tf_edges = read_regulondb(raw_dir / "NetworkRegulatorGene.tsv")
    sigma_edges = read_regulondb(raw_dir / "NetworkSigmaGene.tsv")
    genes = read_regulondb(raw_dir / "GeneProductSet.tsv")
    operons = read_regulondb(raw_dir / "OperonSet.tsv")

    gene_counts = Counter(genes["geneName"])
    tf_by_id = dict(zip(tfs["id"], tfs["name"]))
    if len(set(tfs["name"])) != len(tfs):
        raise ValueError("TFSet contains duplicate TF names")
    tf_genes = {
        r["name"]: tuple(r["geneCodingForTF"].split("|"))
        for _, r in tfs.iterrows()
        if r["name"] not in TF_ALIASES
    }

    inputs: dict = defaultdict(dict)

    def add(regulator: str, gene: str, sign: str, confidence: str) -> None:
        """Record one regulator -> gene interaction, refusing anything unexpected."""
        if sign not in SIGNS or confidence not in CONFIDENCES:
            raise ValueError(f"{regulator} -> {gene}: unknown sign {sign!r} or confidence {confidence!r}")
        if gene_counts[gene] != 1:  # gene names are the join key, so they must be unambiguous
            raise ValueError(f"{regulator} -> {gene}: gene name occurs {gene_counts[gene]} times")
        if regulator in inputs[gene]:
            raise ValueError(f"duplicate interaction {regulator} -> {gene}")
        inputs[gene][regulator] = (sign, confidence)

    n_unsigned = 0
    for _, r in tf_edges.iterrows():
        if r["regulatorId"] not in tf_by_id:
            continue  # small RNAs, ppGpp and other proteins are excluded
        if r["function"] == "":
            n_unsigned += 1  # no recorded sign: dropped
            continue
        name = tf_by_id[r["regulatorId"]]
        add(TF_ALIASES.get(name, name), r["regulatedGeneName"], r["function"], r["confidenceLevel"])
    for _, r in sigma_edges.iterrows():
        if r["sigmaName"] == IMPLICIT_SIGMA:
            continue
        if r["sigmaName"] not in SIGMA_GENES:
            raise ValueError(f"unknown sigma factor {r['sigmaName']!r}")
        add(r["sigmaName"], r["regulatedGeneName"], r["function"], r["confidenceLevel"])

    operon_of = {}
    for _, r in operons.iterrows():
        for g in r["operonGenes"].split("|"):
            if g in operon_of:
                raise ValueError(f"gene {g} is in two operons")
            operon_of[g] = r["operonId"]
    return RawInteractions(tf_genes, dict(inputs), sorted(gene_counts), operon_of, n_unsigned)


def designate_subunits(raw: RawInteractions) -> dict:
    """Choose the gene that gives each regulator its transcription (SPEC section 4).

    Args: raw: parsed interactions.
    Returns: regulator name -> designated gene. For several subunits: the one with the
        most regulators. A tie is accepted only if the tied genes have identical inputs
        (then the choice cannot matter; the first alphabetically is named); otherwise
        ValueError.
    """
    designated = dict(SIGMA_GENES)
    for tf, subunits in raw.tf_genes.items():
        most = max(len(raw.inputs.get(g, {})) for g in subunits)
        tied = sorted(g for g in subunits if len(raw.inputs.get(g, {})) == most)
        signed = {frozenset((r, v[0]) for r, v in raw.inputs.get(g, {}).items()) for g in tied}
        if len(signed) > 1:
            raise ValueError(f"{tf}: subunits {tied} tie but have different inputs")
        designated[tf] = tied[0]
    return designated


def merge_outputs(raw: RawInteractions) -> dict:
    """Group output genes that are identical in the model (SPEC section 4).

    Args: raw: parsed interactions.
    Returns: output node name -> tuple of its genes (sorted). Output genes encode no TF
        or sigma factor and have at least one regulator. Two are merged if they share an
        operon and have the same regulators with the same signs (dual = own category).
    """
    encoding = {g for subunits in raw.tf_genes.values() for g in subunits}
    # every TF subunit gene is excluded, so non-designated subunits are dropped here
    encoding |= set(SIGMA_GENES.values()) | {IMPLICIT_SIGMA_GENE}
    groups = defaultdict(list)
    for g in raw.genes:
        if g in encoding or not raw.inputs.get(g):
            continue
        signed = frozenset((r, sign) for r, (sign, _) in raw.inputs[g].items())
        # a gene without an operon entry gets a private key, so it is never merged
        groups[(raw.operon_of.get(g, "gene:" + g), signed)].append(g)
    return {"/".join(sorted(gs)): tuple(sorted(gs)) for gs in groups.values()}


def draw_dual_signs(interactions: list, seed: int) -> dict:
    """Fix the random sign of each dual interaction (SPEC section 4).

    Args: interactions: (regulator, target key) pairs; seed: base seed.
    Returns: pair -> +1 or -1. Pairs are sorted first, so the result does not depend on
        input order. Uses its own random stream (CLAUDE.md, offset 0).
    """
    rng = np.random.default_rng(seed + DUAL_SIGN_OFFSET)
    pairs = sorted(set(interactions))
    return {p: int(x) for p, x in zip(pairs, rng.choice([-1, 1], size=len(pairs)))}


def break_cycles(edges: dict, protected: set) -> list:
    """Smallest set of edges whose removal makes the graph acyclic (SPEC section 4).

    Args: edges: (regulator, target) -> confidence, without self-loops.
        protected: targets (the sigma factors) whose incoming edges are kept if possible.
    Returns: sorted list of removed edges, minimizing in order (1) edges into protected
        targets, (2) number of edges, (3) strong or confirmed edges.

    Method: each node gets an integer position; an edge is either removed or goes from a
    lower to a higher position. Solved to proven optimality per strongly connected component.
    """
    graph = nx.DiGraph(sorted(edges))
    removed = []
    for component in sorted((sorted(c) for c in nx.strongly_connected_components(graph)), key=lambda c: c[0]):
        if len(component) == 1:
            continue
        inside = set(component)
        es = [e for e in sorted(edges) if e[0] in inside and e[1] in inside]
        m, n = len(es), len(component)
        # Variables: m binaries "edge removed", then n positions.
        pos = {v: m + k for k, v in enumerate(component)}
        rows = np.zeros((m, m + n))
        for k, (a, b) in enumerate(es):
            rows[k, pos[b]], rows[k, pos[a]], rows[k, k] = 1, -1, n  # pos_b - pos_a + n*removed >= 1
        # Each level outweighs the largest possible total of the levels below it.
        cost = [
            1 * (edges[e] not in WEAK) + (m + 1) * 1 + (m + 1) ** 2 * (e[1] in protected) for e in es
        ]
        res = milp(
            np.r_[cost, np.zeros(n)],
            constraints=LinearConstraint(rows, 1, np.inf),
            integrality=np.r_[np.ones(m), np.zeros(n)],
            bounds=Bounds(0, np.r_[np.ones(m), np.full(n, n - 1)]),
            # the default 1e-4 gap could hide a level-3 difference, so demand a zero gap
            options={"mip_rel_gap": 0.0, "time_limit": 600},
        )
        if res.status != 0:
            raise RuntimeError(f"cycle breaking not solved to optimality: {res.message}")
        removed += [e for k, e in enumerate(es) if res.x[k] > 0.5]
    check = graph.copy()
    check.remove_edges_from(removed)
    if not nx.is_directed_acyclic_graph(check):
        raise RuntimeError("cycles remain after cycle breaking")
    return sorted(removed)


SIGNAL_KINDS = ["molecule", "phosphorylation", "sigma"]  # order of signal components


def load_sensors(path: Path, regulators: set) -> tuple:
    """Read the curated sensor table and number the signals (SPEC section 4).

    Args: path: sensor_table.tsv; regulators: names of nodes allowed to sense.
    Returns: (signals, links). signals: DataFrame index, name, kind, ordered by kind then
        name. links: DataFrame node, signal, sign, kind, source, signal_index.
        Raises ValueError on unknown nodes, kinds or signs, duplicates, or a sigma factor
        without exactly one signal.
    """
    links = pd.read_csv(path, sep="\t", keep_default_na=False)
    if not set(links["node"]) <= regulators:
        raise ValueError(f"sensor table has unknown nodes {sorted(set(links['node']) - regulators)}")
    if not set(links["kind"]) <= set(SIGNAL_KINDS) or not links["sign"].isin([-1, 1]).all():
        raise ValueError("sensor table has an unknown kind or sign")
    if links.duplicated(["node", "signal"]).any():
        raise ValueError("sensor table has duplicate links")
    for s in SIGMA_GENES:
        if list(links[links["node"] == s]["kind"]) != ["sigma"]:
            raise ValueError(f"{s} must have exactly one dedicated signal")
    signals = links[["signal", "kind"]].drop_duplicates()
    if signals["signal"].duplicated().any():
        raise ValueError("a signal has two kinds")
    rank = signals["kind"].map(SIGNAL_KINDS.index)
    signals = signals.assign(rank=rank).sort_values(["rank", "signal"], ignore_index=True)
    signals = pd.DataFrame({"index": range(len(signals)), "name": signals["signal"], "kind": signals["kind"]})
    number = dict(zip(signals["name"], signals["index"]))
    return signals, links.assign(signal_index=links["signal"].map(number))


def prune_signals(signals: pd.DataFrame, links: pd.DataFrame, edges: pd.DataFrame, outputs: set) -> tuple:
    """Remove signals that cannot matter and merge signals that act identically (SPEC section 4).

    Dead: no sensing node of the signal is an ancestor of an output node, so no output can
    respond. Redundant: signals acting on exactly the same nodes with the same signs, or with
    all signs flipped, enter the model only through one combination, so they are merged into
    one signal. The merged signal keeps the name and signs of a representative: the
    alphabetically first member that is positive on the group's first sensing node
    (alphabetical), or the alphabetically first member if none is.

    Args: signals, links: from load_sensors; edges: kept edges (regulator, target);
        outputs: names of the output nodes.
    Returns: (signals, links, n_dead, n_merged). signals gains the column 'members': the
        original signals joined by '|', each with its sign relative to the representative
        (e.g. '+L-arabinose|-D-fucose'). links keeps only the representatives' rows;
        signal_index is renumbered. n_dead, n_merged: numbers of signals removed.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(links["node"])
    graph.add_edges_from(zip(edges["regulator"], edges["target"]))
    reaches_output = {v for v in set(links["node"]) if nx.descendants(graph, v) & outputs}
    groups = defaultdict(list)  # (nodes, signs relative to the first node) -> [(signal, sign on first node)]
    n_dead = 0
    for name in signals["name"]:  # kind then name order, so members come out alphabetical
        rows = links[links["signal"] == name].sort_values("node")
        if not set(rows["node"]) & reaches_output:
            n_dead += 1
            continue
        first = int(rows["sign"].iloc[0])
        kind = signals.loc[signals["name"] == name, "kind"].iloc[0]
        groups[(kind, tuple(rows["node"]), tuple(rows["sign"] * first))].append((name, first))
    keep, members = [], {}
    for group in groups.values():
        rep, rep_sign = next((m for m in group if m[1] > 0), group[0])
        keep.append(rep)
        members[rep] = "|".join(("+" if sign == rep_sign else "-") + name for name, sign in group)
    signals = signals[signals["name"].isin(keep)].reset_index(drop=True)
    signals = signals.assign(index=range(len(signals)), members=signals["name"].map(members))
    number = dict(zip(signals["name"], signals["index"]))
    links = links[links["signal"].isin(keep)]
    links = links.assign(signal_index=links["signal"].map(number)).reset_index(drop=True)
    return signals, links, n_dead, sum(len(g) - 1 for g in groups.values())


def responsive_nodes(edges: pd.DataFrame, sensing: set) -> set:
    """Nodes whose value can depend on a signal: sensing nodes and everything downstream.

    Args: edges: DataFrame with regulator and target; sensing: names of sensing nodes.
    Returns: set of node names (SPEC section 3, n_eff).
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(sensing)
    graph.add_edges_from(zip(edges["regulator"], edges["target"]))
    return set(sensing).union(*(nx.descendants(graph, v) for v in sensing))


def build_network(raw_dir: Path, sensor_table: Path, seed: int = 0) -> dict:
    """Build the full network (SPEC section 4).

    Args: raw_dir: RegulonDB folder; sensor_table: curated sensor_table.tsv;
        seed: base seed for dual signs.
    Returns: dict with 'nodes', 'edges', 'removed', 'signals', 'sensors' (DataFrames, columns documented in
        data/processed/README.md) and 'meta' (dict of counts).
    """
    raw = load_raw(raw_dir)
    designated = designate_subunits(raw)
    outputs = merge_outputs(raw)

    # Each node takes its inputs from one representative gene (merged genes are identical).
    # Confidence may differ within a group; it only matters for cycles, where outputs never appear.
    source_gene = {**designated, **{name: genes[0] for name, genes in outputs.items()}}
    # Dual signs are drawn per (regulator, promoter key); nodes sharing a gene share the key.
    dual = [
        (r, key)
        for node, key in source_gene.items()
        for r, (sign, _) in raw.inputs.get(key, {}).items()
        if sign == "-+"
    ]
    dual_sign = draw_dual_signs(dual, seed)

    records = []
    for node, gene in source_gene.items():
        for r, (sign, confidence) in raw.inputs.get(gene, {}).items():
            value = {"+": 1, "-": -1}.get(sign) or dual_sign[(r, gene)]
            records.append((r, node, value, sign, confidence))
    edges = pd.DataFrame(records, columns=["regulator", "target", "sign", "regulondb_sign", "confidence"])
    unknown = set(edges["regulator"]) - set(designated)
    if unknown:
        raise ValueError(f"edges from regulators that are not nodes: {sorted(unknown)}")

    # Self-loops first, then the remaining cycles (only regulators can be in a cycle).
    is_loop = edges["regulator"] == edges["target"]
    reg_edges = edges[~is_loop & edges["target"].isin(designated)]
    cut = set(
        break_cycles(
            {(r, t): c for r, t, c in zip(reg_edges["regulator"], reg_edges["target"], reg_edges["confidence"])},
            set(SIGMA_GENES),
        )
    )
    is_cut = pd.Series([(r, t) in cut for r, t in zip(edges["regulator"], edges["target"])], index=edges.index)
    removed = pd.concat(
        [edges[is_loop].assign(reason="self-loop"), edges[is_cut].assign(reason="cycle")], ignore_index=True
    )
    kept = edges[~is_loop & ~is_cut]

    # Level = longest path from a node without regulators; sorting by it is topological.
    graph = nx.DiGraph()
    graph.add_nodes_from(source_gene)
    graph.add_edges_from(zip(kept["regulator"], kept["target"]))
    level = {}
    for v in nx.lexicographical_topological_sort(graph):
        level[v] = 1 + max((level[u] for u in graph.predecessors(v)), default=-1)
    regulators = sorted(designated, key=lambda v: (level[v], v))
    out_nodes = sorted(outputs, key=lambda v: (level[v], v))  # outputs always last
    order = regulators + out_nodes
    index = {v: k for k, v in enumerate(order)}
    nodes = pd.DataFrame(
        {
            "index": range(len(order)),
            "name": order,
            "kind": ["output" if v in outputs else "sigma" if v in SIGMA_GENES else "tf" for v in order],
            "genes": ["|".join(outputs.get(v, (source_gene[v],))) for v in order],
            "level": [level[v] for v in order],
        }
    )
    kept = kept.assign(regulator_index=kept["regulator"].map(index), target_index=kept["target"].map(index))
    kept = kept.sort_values(["target_index", "regulator_index"], ignore_index=True)
    if not (kept["regulator_index"] < kept["target_index"]).all():
        raise RuntimeError("node order is not topological")
    removed = removed.sort_values(["reason", "target", "regulator"], ignore_index=True)

    signals, sensors = load_sensors(sensor_table, set(designated))
    n_curated = len(signals)
    signals, sensors, n_dead, n_merged = prune_signals(signals, sensors, kept, set(outputs))
    sensors = sensors.assign(node_index=sensors["node"].map(index))
    sensors = sensors.sort_values(["node_index", "signal_index"], ignore_index=True)
    responsive = responsive_nodes(kept, set(sensors["node"]))

    subunits = {g for gs in raw.tf_genes.values() for g in gs}
    indegree = kept[kept["target"].isin(outputs)].groupby("target").size()
    meta = {
        "regulondb_release": "14.5.1",
        "seed": seed,
        "n_signals": len(signals),
        "n_signals_curated": n_curated,
        "n_signals_dead_removed": n_dead,
        "n_signals_merged_away": n_merged,
        "n_sensor_links": len(sensors),
        "n_sensing_nodes": int(sensors["node"].nunique()),
        # n_eff counts TFs; sigma factors are TF-like, so both counts are given
        "n_eff_tf": len(responsive & set(nodes[nodes["kind"] == "tf"]["name"])),
        "n_eff_tf_and_sigma": len(responsive & set(designated)),
        "n_out_responsive": len(responsive & set(outputs)),
        "n_tf": int((nodes["kind"] == "tf").sum()),
        "n_sigma": int((nodes["kind"] == "sigma").sum()),
        "n_output_genes_before_merging": sum(len(g) for g in outputs.values()),
        "n_out": len(outputs),
        "n_edges": len(kept),
        "n_edges_to_regulators": int(kept["target"].isin(designated).sum()),
        "n_self_loops_removed": int(is_loop.sum()),
        "n_cycle_edges_removed": len(cut),
        "n_cycle_edges_removed_weak": int(edges[is_cut]["confidence"].isin(WEAK).sum()),
        "n_unsigned_edges_dropped": raw.n_unsigned,
        "n_dual_interactions": len(dual_sign),
        "dropped_subunit_genes": sorted(subunits - set(designated.values())),
        "n_levels": int(nodes["level"].max()) + 1,
        "output_in_degree": {str(k): int(v) for k, v in sorted(Counter(indegree).items())},
    }
    return {"nodes": nodes, "edges": kept, "removed": removed, "signals": signals, "sensors": sensors, "meta": meta}


def build_d1(net: dict, n_tf: int = 18, n_out: int = 500, seed: int = 0) -> dict:
    """Scaled-down D1 network (SPEC section 4) from a built or loaded full network.

    Keeps the n_tf TFs with the most targets (ties alphabetical), all sigma factors, and
    n_out output nodes sampled uniformly from those they regulate (stream offset 8). Layers
    are recomputed within the subnetwork; signals that no kept node senses are dropped.
    Returns the same kind of dict as build_network.
    """
    nodes, edges = net["nodes"], net["edges"]
    kind = dict(zip(nodes["name"], nodes["kind"]))
    n_targets = Counter(edges["regulator"])
    tfs = sorted((v for v in kind if kind[v] == "tf"), key=lambda v: (-n_targets[v], v))[:n_tf]
    regs = set(tfs) | {v for v in kind if kind[v] == "sigma"}
    pool = sorted({t for r, t in zip(edges["regulator"], edges["target"]) if r in regs and kind[t] == "output"})
    if len(pool) < n_out:
        raise ValueError(f"only {len(pool)} output nodes are regulated, {n_out} requested")
    chosen = set(np.random.default_rng(seed + D1_OFFSET).choice(pool, size=n_out, replace=False).tolist())
    keep = regs | chosen
    kept = edges[edges["regulator"].isin(regs) & edges["target"].isin(keep)]
    graph = nx.DiGraph()
    graph.add_nodes_from(keep)
    graph.add_edges_from(zip(kept["regulator"], kept["target"]))
    level = {}
    for v in nx.lexicographical_topological_sort(graph):
        level[v] = 1 + max((level[u] for u in graph.predecessors(v)), default=-1)
    order = sorted(regs, key=lambda v: (level[v], v)) + sorted(chosen, key=lambda v: (level[v], v))
    index = {v: k for k, v in enumerate(order)}
    sub = nodes.set_index("name").loc[order].reset_index()
    sub = sub.assign(index=range(len(order)), level=[level[v] for v in order])[["index", "name", "kind", "genes", "level"]]
    kept = kept.assign(regulator_index=kept["regulator"].map(index), target_index=kept["target"].map(index))
    kept = kept.sort_values(["target_index", "regulator_index"], ignore_index=True)
    sensors = net["sensors"][net["sensors"]["node"].isin(regs)]
    signals = net["signals"][net["signals"]["name"].isin(sensors["signal"])]
    signals = signals.assign(index=range(len(signals))).reset_index(drop=True)
    number = dict(zip(signals["name"], signals["index"]))
    sensors = sensors.assign(signal_index=sensors["signal"].map(number), node_index=sensors["node"].map(index))
    sensors = sensors.sort_values(["node_index", "signal_index"], ignore_index=True)
    responsive = responsive_nodes(kept, set(sensors["node"]))
    indegree = kept[kept["target"].isin(chosen)].groupby("target").size()
    meta = {
        "parent": net["meta"]["regulondb_release"], "seed": seed, "n_tf": n_tf, "n_sigma": len(regs) - n_tf,
        "n_out": n_out, "n_output_pool": len(pool), "n_edges": len(kept), "n_signals": len(signals),
        "n_sensing_nodes": int(sensors["node"].nunique()), "n_eff_tf_and_sigma": len(responsive & regs),
        "n_out_responsive": len(responsive & chosen), "n_layers": int(max(level[v] for v in regs)) + 1,
        "output_in_degree": {str(k): int(v) for k, v in sorted(Counter(indegree).items())},
    }
    removed = net["removed"][net["removed"]["regulator"].isin(regs) & net["removed"]["target"].isin(keep)]
    return {"nodes": sub, "edges": kept, "removed": removed.reset_index(drop=True), "signals": signals,
            "sensors": sensors, "meta": meta}


# key in the network dict -> file name in data/processed
TABLES = {k: k for k in ("nodes", "edges", "signals", "sensors")} | {"removed": "removed_edges"}


def save_network(net: dict, out_dir: Path) -> None:
    """Write a network as TSV plus JSON (SPEC section 4).

    Args: net: result of build_network; out_dir: destination folder.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, name in TABLES.items():
        net[key].to_csv(out_dir / f"{name}.tsv", sep="\t", index=False, lineterminator="\n")
    (out_dir / "network.json").write_text(json.dumps(net["meta"], indent=2) + "\n")


def load_network(in_dir: Path) -> dict:
    """Read a processed network and check it (SPEC sections 4 and 5).

    Args: in_dir: folder written by save_network.
    Returns: build_network's dict plus two int8 arrays: 'sign' (N, N), with
        sign[i, j] = +1/-1 for regulator j acting on node i, 0 for no edge; and
        'sensor_sign' (N, d), with sensor_sign[i, k] = +1/-1 for signal k on node i.
        Raises ValueError if the order is not topological or an output regulates.
    """
    in_dir = Path(in_dir)
    read = lambda name: pd.read_csv(in_dir / f"{name}.tsv", sep="\t", keep_default_na=False)
    net = {key: read(name) for key, name in TABLES.items()}
    net["meta"] = json.loads((in_dir / "network.json").read_text())
    i, j = net["edges"]["target_index"].to_numpy(), net["edges"]["regulator_index"].to_numpy()
    if not (j < i).all():
        raise ValueError("network is not in topological order")
    if (net["nodes"]["kind"].to_numpy()[j] == "output").any():
        raise ValueError("an output node has outgoing edges")
    sign = np.zeros((len(net["nodes"]),) * 2, dtype=np.int8)
    sign[i, j] = net["edges"]["sign"].to_numpy()
    net["sign"] = sign
    sensor_sign = np.zeros((len(net["nodes"]), len(net["signals"])), dtype=np.int8)
    sensor_sign[net["sensors"]["node_index"], net["sensors"]["signal_index"]] = net["sensors"]["sign"]
    net["sensor_sign"] = sensor_sign
    return net
