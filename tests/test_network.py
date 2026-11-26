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
    return nw.build_network(ROOT / "data/raw", ROOT / "data/curated/sensor_table.tsv", seed=0)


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


def test_sensor_map(built, tmp_path):
    nw.save_network(built, tmp_path)
    net = nw.load_network(tmp_path)
    s = net["sensor_sign"]
    assert s.shape == (len(net["nodes"]), 123)  # 143 curated - 2 dead - 18 merged away
    assert (s != 0).sum() == len(net["sensors"]) == 141
    kinds = net["nodes"]["kind"].to_numpy()
    assert (s[kinds == "output"] == 0).all()  # only regulators sense
    assert ((s[kinds == "sigma"] == 1).sum(axis=1) == 1).all()
    row = net["sensors"].iloc[0]
    assert s[row["node_index"], row["signal_index"]] == row["sign"]
    # a shared molecule is one column with several nodes
    k = net["signals"].set_index("name").loc["D-galactose", "index"]
    assert set(net["nodes"]["name"][s[:, k] != 0]) == {"GalR", "GalS"}


def test_sensor_table_rejects_bad_rows(tmp_path):
    good = "".join(f"{s}\tsigma:{s}\t1\tsigma\tx\n" for s in nw.SIGMA_GENES)
    head = "node\tsignal\tsign\tkind\tsource\n"
    f = tmp_path / "s.tsv"
    f.write_text(head + good)
    assert len(nw.load_sensors(f, set(nw.SIGMA_GENES))[0]) == 6
    for bad in ("Nope\tm\t1\tmolecule\tx\n", "sigma19\tm\t2\tmolecule\tx\n", "sigma19\tm\t1\tmolecule\tx\n"):
        f.write_text(head + good + bad)
        with pytest.raises(ValueError):
            nw.load_sensors(f, set(nw.SIGMA_GENES))


def test_responsive_nodes():
    import pandas as pd

    e = pd.DataFrame({"regulator": ["a", "b", "x"], "target": ["b", "c", "c"]})
    assert nw.responsive_nodes(e, {"a"}) == {"a", "b", "c"}


def test_committed_sensor_table_is_current(monkeypatch):
    """data/curated/sensor_table.tsv matches what its script builds."""
    import pandas as pd

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import build_sensor_table as bst

    saved = pd.read_csv(ROOT / "data/curated/sensor_table.tsv", sep="\t", keep_default_na=False)
    pd.testing.assert_frame_equal(bst.build_table(), saved, check_dtype=False)


def test_committed_network_is_current(built, tmp_path):
    """data/processed matches what the code builds from data/raw."""
    nw.save_network(built, tmp_path)
    for name in [f"{n}.tsv" for n in nw.TABLES.values()] + ["network.json"]:
        assert (tmp_path / name).read_text() == (ROOT / "data" / "processed" / name).read_text(), name


def test_prune_signals(built):
    """Dead signals are removed and signals acting identically are merged (SPEC section 4)."""
    signals, sensors, meta = built["signals"], built["sensors"], built["meta"]
    assert meta["n_signals_curated"] == 143 and meta["n_signals_dead_removed"] == 2
    assert meta["n_signals_merged_away"] == 18 and len(signals) == 123
    # the sensors of the dead signals have no targets, so they no longer sense
    assert not {"YebK", "AlaS"} & set(sensors["node"])
    # a merged group keeps one representative and records every member with its relative sign
    members = signals.set_index("name")["members"]
    assert members["L-arabinose"] == "-D-fucose|+L-arabinose"
    assert "D-fucose" not in set(signals["name"])
    assert sum(len(m.split("|")) for m in members) == 141  # every live curated signal appears once
    # no two remaining signals act on the same nodes with the same or opposite signs
    cols = set()
    for _, g in sensors.groupby("signal"):
        g = g.sort_values("node")
        key = (tuple(g["node"]), tuple(g["sign"] * g["sign"].iloc[0]))
        assert key not in cols
        cols.add(key)
