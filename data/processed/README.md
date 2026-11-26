# Processed network

Built by `python scripts/build_network.py` from `data/raw/` and
`data/curated/sensor_table.tsv`; do not edit by hand (SPEC section 4). The sensor table
is itself built by `python scripts/build_sensor_table.py`.

Use `grnnn.network.load_network("data/processed")` to read everything, including the
sign matrix `sign` (N, N) and sensor matrix `sensor_sign` (N, d).

- `nodes.tsv`: `index` (topological order, outputs last), `name`, `kind` (tf, sigma,
  output), `genes` (designated gene, or the merged genes separated by `|`), `level`
  (longest path from a node without regulators).
- `edges.tsv`: `regulator`, `target`, `sign` (+1/-1, dual signs already drawn),
  `regulondb_sign` (+, -, -+), `confidence` (C, S, W, ?; for a merged group, that of its
  first gene), `regulator_index`, `target_index`.
- `removed_edges.tsv`: edges removed to make the network feedforward, with `reason`
  (self-loop or cycle).
- `signals.tsv`: `index` (component of the signal vector), `name`, `kind` (molecule,
  phosphorylation, sigma), `members` (the curated signals merged into this one, joined by
  `|`, each with its sign relative to the named one, e.g. `-D-fucose|+L-arabinose`).
- `sensors.tsv`: which signal acts on which node: `node`, `signal`, `sign` (+1/-1),
  `kind`, `source`, `signal_index`, `node_index`.
- `network.json`: release, seed and summary counts.
