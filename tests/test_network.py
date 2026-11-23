"""Tests for the data and network module (SPEC section 4)."""

import itertools
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from grnnn import network as nw

ROOT = Path(__file__).resolve().parents[1]


def make_raw(inputs, tf_genes=None, operon_of=None, genes=None):
    """Small RawInteractions for unit tests."""
    return nw.RawInteractions(tf_genes or {}, inputs, sorted(genes or inputs), operon_of or {}, 0)


def test_read_skips_comments_and_pads(tmp_path):
    f = tmp_path / "x.tsv"
    f.write_text("# License\n1)id\t2)name\na\tb\nc\n")
    assert nw.read_regulondb(f).values.tolist() == [["a", "b"], ["c", ""]]
    f.write_text("1)id\na\tb\n")
    with pytest.raises(ValueError):
        nw.read_regulondb(f)


def test_subunit_choice_and_ambiguous_tie():
    one, two = {"X": ("+", "S")}, {"X": ("+", "S"), "Y": ("-", "S")}
    raw = make_raw({"a": one, "b": two}, {"AB": ("a", "b")})
    assert nw.designate_subunits(raw)["AB"] == "b"
    with pytest.raises(ValueError):  # same number of inputs, different sign
        nw.designate_subunits(make_raw({"a": one, "b": {"X": ("-", "S")}}, {"AB": ("a", "b")}))


def test_merging_rules():
    plus, dual = {"X": ("+", "S")}, {"X": ("-+", "S")}
    raw = make_raw(
        {"a": plus, "b": {"X": ("+", "W")}, "c": dual, "d": plus, "e": plus, "t": plus, "rpoD": plus},
        tf_genes={"T": ("t",)},
        operon_of={"a": "1", "b": "1", "c": "1", "d": "2", "t": "1", "u": "1"},
        genes=["a", "b", "c", "d", "e", "t", "u", "rpoD"],
    )
    # a, b merge (confidence ignored); c differs in sign; d other operon; e no operon;
    # t (TF gene), u (unregulated) and rpoD are not outputs.
    assert set(nw.merge_outputs(raw)) == {"a/b", "c", "d", "e"}


def test_dual_signs_reproducible_and_order_free():
    pairs = [("X", str(k)) for k in range(50)]
    signs = nw.draw_dual_signs(pairs, 0)
    assert signs == nw.draw_dual_signs(pairs[::-1], 0)
    assert set(signs.values()) == {-1, 1} and signs != nw.draw_dual_signs(pairs, 1)


def test_break_cycles_priorities():
    # tie on count: the weak edge goes
    assert nw.break_cycles({("a", "b"): "S", ("b", "a"): "W"}, set()) == [("b", "a")]
    # protection outranks confidence
    assert nw.break_cycles({("a", "b"): "S", ("b", "a"): "W"}, {"a"}) == [("a", "b")]
    # one strong edge is preferred over two weak ones
    two = {("a", "b"): "S", ("b", "c"): "W", ("c", "a"): "W", ("b", "d"): "W", ("d", "a"): "W"}
    assert nw.break_cycles(two, set()) == [("a", "b")]


def test_break_cycles_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(15):
        pairs = [p for p in itertools.permutations("abcde", 2) if rng.random() < 0.45]
        edges = {p: ("S" if rng.random() < 0.5 else "W") for p in pairs}
        score = lambda r: (sum(e[1] == "a" for e in r), len(r), sum(edges[e] == "S" for e in r))
        best = min(
            score(r)
            for k in range(len(pairs) + 1)
            for r in itertools.combinations(pairs, k)
            if nx.is_directed_acyclic_graph(nx.DiGraph([e for e in pairs if e not in r]))
        )
        assert score(nw.break_cycles(edges, {"a"})) == best


@pytest.fixture(scope="module")
def built():
    """The real network, built from the raw files."""
    return nw.build_network(ROOT / "data" / "raw", seed=0)


def test_real_network_structure(built):
    nodes, edges, meta = built["nodes"], built["edges"], built["meta"]
    assert (meta["n_tf"], meta["n_sigma"], meta["n_unsigned_edges_dropped"]) == (242, 6, 20)
    assert "RpoN" not in set(nodes["name"])  # merged into sigma54
    s54 = edges[edges["regulator"] == "sigma54"]
    assert set(s54[s54["sign"] == -1]["target"].str.split("/").explode()) >= {"fadL", "mutM"}
    others = edges[edges["regulator"].isin(set(nw.SIGMA_GENES) - {"sigma54"})]
    assert (others["sign"] == 1).all()
    assert not edges.duplicated(["regulator", "target"]).any()
    # every output node is regulated
    assert set(nodes[nodes["kind"] == "output"]["name"]) <= set(edges["target"])
    # only one edge into a sigma factor is lost to cycle breaking
    cyc = built["removed"][built["removed"]["reason"] == "cycle"]
    assert cyc["target"].isin(nw.SIGMA_GENES).sum() == 1


def test_shared_gene_nodes_get_same_drawn_signs(built):
    """Nodes encoded by the same gene have the same signed inputs, apart from removed edges."""
    edges, nodes = built["edges"], built["nodes"]
    import pandas as pd

    allin = pd.concat([edges, built["removed"]])
    regs = nodes[nodes["kind"] != "output"]
    for _, group in regs.groupby("genes"):
        seen = {frozenset(zip(d["regulator"], d["sign"])) for d in
                (allin[allin["target"] == n] for n in group["name"])}
        assert len(seen) == 1


def test_save_load_round_trip(built, tmp_path):
    nw.save_network(built, tmp_path)
    net = nw.load_network(tmp_path)
    assert (np.triu(net["sign"]) == 0).all()  # regulators precede targets
    assert (net["sign"] != 0).sum() == len(built["edges"])
    row = built["edges"].iloc[0]
    assert net["sign"][row["target_index"], row["regulator_index"]] == row["sign"]


def test_committed_network_is_current(built, tmp_path):
    """data/processed matches what the code builds from data/raw."""
    nw.save_network(built, tmp_path)
    for name in ("nodes.tsv", "edges.tsv", "removed_edges.tsv", "network.json"):
        assert (tmp_path / name).read_text() == (ROOT / "data" / "processed" / name).read_text(), name
