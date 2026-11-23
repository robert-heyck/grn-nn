"""Build data/processed/ from data/raw/ (SPEC section 4). Run from anywhere."""

import json
from pathlib import Path

from grnnn.network import build_network, save_network

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    network = build_network(ROOT / "data/raw", ROOT / "data/curated/sensor_table.tsv", seed=0)  # seed 0: SPEC section 4
    save_network(network, ROOT / "data" / "processed")
    print(json.dumps(network["meta"], indent=2))
