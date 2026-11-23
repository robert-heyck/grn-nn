"""Build the sensor table: which signal acts on which node, and its sign (SPEC section 4).

Writes data/curated/sensor_table.tsv (approved 2026-11-23), which build_network.py reads.
"""

import html
import re
from pathlib import Path

import pandas as pd

from grnnn.network import SIGMA_GENES, TF_ALIASES, read_regulondb

ROOT = Path(__file__).resolve().parents[1]

# Different RegulonDB names for one molecule, including conformation labels
# that appear in the effector columns.
SAME_MOLECULE = {
    "MetJ-S-adenosylmethionine": "S-adenosyl-L-methionine",
    "ZntR-Zn2+ transcriptional activator": "Zn2+",
    "MntR-Mn2+": "Mn2+",
    "CueR-Cu+": "Cu+",
    "ethidium bromide": "ethidium",
}
# TFs listing one molecule with both signs: set positive (decision 2026-11-23).
BOTH_SIGNS_POSITIVE = {"MetJ", "ZntR", "MntR", "NikR", "CueR"}
# Sensors missing from RegulonDB: TF, signal, sign, source.
ADDED = [
    ("FNR", "oxygen", -1, "PMID 9282732"),
    ("OxyR", "hydrogen peroxide", 1, "PMID 9497290"),
    ("SoxR", "redox-cycling compounds", 1, "PMID 11179804"),
    ("NorR", "nitric oxide", 1, "PMID 18433632"),
    ("ArgR", "L-arginine", 1, "PMID 1640457"),
    ("AraC", "L-arabinose", 1, "PMID 20491933"),
    ("OmpR", "phosphorylation:OmpR", 1, "PMID 2668953"),
    ("TorR", "phosphorylation:TorR", 1, "PMID 11274133"),
]


def molecules(field: str) -> set:
    """Clean one RegulonDB effector field ('|'-separated, HTML) into molecule names."""
    names = (re.sub(r"<[^>]+>", "", html.unescape(x)).strip() for x in field.split("|"))
    return {SAME_MOLECULE.get(n, n) for n in names if n}


def build_table() -> pd.DataFrame:
    """Return the sensor table: node, signal, sign (+1/-1), kind, source.

    Raises ValueError if a molecule has both signs on a TF without a logged decision.
    """
    rows = []
    for _, r in read_regulondb(ROOT / "data/raw/TFSet.tsv").iterrows():
        if r["name"] in TF_ALIASES:  # RpoN is the sigma54 node
            continue
        active = molecules(r["tfActiveConformationsEffector"])
        inactive = molecules(r["tfInactiveConformationsEffector"])
        for m in sorted(active | inactive):
            if m in active and m in inactive and r["name"] not in BOTH_SIGNS_POSITIVE:
                raise ValueError(f"{r['name']}: {m} has both signs")
            # in both lists -> positive, by the decision above
            rows.append((r["name"], m, 1 if m in active else -1, "molecule", "RegulonDB 14.5.1"))
        if not (active | inactive) and "phosphorylated" in r["tfActiveConformations"].lower():
            rows.append((r["name"], f"phosphorylation:{r['name']}", 1, "phosphorylation", "RegulonDB 14.5.1"))
    for tf, signal, sign, source in ADDED:
        rows.append((tf, signal, sign, "phosphorylation" if ":" in signal else "molecule", source))
    for s in SIGMA_GENES:
        rows.append((s, f"sigma:{s}", 1, "sigma", "SPEC section 4"))
    t = pd.DataFrame(rows, columns=["node", "signal", "sign", "kind", "source"])
    if t.duplicated(["node", "signal"]).any():
        raise ValueError("duplicate sensor link")
    return t.sort_values(["kind", "signal", "node"], ignore_index=True)


if __name__ == "__main__":
    table = build_table()
    table.to_csv(ROOT / "data/curated/sensor_table.tsv", sep="\t", index=False, lineterminator="\n")
    print(f"{len(table)} links, {table['signal'].nunique()} signals, {table['node'].nunique()} sensing nodes")
    print(table.groupby("kind").agg(links=("node", "size"), signals=("signal", "nunique"), nodes=("node", "nunique")))
    shared = table[table.duplicated("signal", keep=False)]
    for s, g in shared.groupby("signal"):
        print(s, "|", ", ".join(f"{n}{'+' if k > 0 else '-'}" for n, k in zip(g["node"], g["sign"])))
    many = table["node"].value_counts()
    print("max signals per node:", many.head(4).to_dict(), "| multi:", int((many > 1).sum()))
