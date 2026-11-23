# Processed network

Built by `python scripts/build_network.py`; do not edit by hand (SPEC section 4).
The sensor map is not included yet (SPEC section 10).

- `nodes.tsv`: `index` (topological order, outputs last), `name`, `kind` (tf, sigma,
  output), `genes` (designated gene, or the merged genes separated by `|`), `level`
  (longest path from a node without regulators).
- `edges.tsv`: `regulator`, `target`, `sign` (+1/-1, dual signs already drawn),
  `regulondb_sign` (+, -, -+), `confidence` (C, S, W, ?; for a merged group, that of its
  first gene), `regulator_index`, `target_index`.
- `removed_edges.tsv`: edges removed to make the network feedforward, with `reason`
  (self-loop or cycle).
- `network.json`: release, seed and summary counts.
