# How the initial network was curated

Written for collaborators and for the write-up. SPEC.md section 4 is the authority;
DECISIONS.md has the dated decisions. The aim is one fixed, shared starting network of
realistic architecture, not exact *E. coli* biology.

**Source.** RegulonDB 14.5.1 (2026-11-11); the files are listed in `data/raw/README.md`.
Used: TFSet, NetworkRegulatorGene, NetworkSigmaGene, GeneProductSet, OperonSet.

## Steps

1. **Regulators.** The 243 TFs in TFSet, and the six alternative sigma factors (54, 38, 32,
   28, 24, 19). RegulonDB also lists sigma54 as the TF RpoN; these are one node, with
   sigma54's positive edges plus RpoN's six repressive edges. This leaves 242 TFs + 6 sigma
   factors. sigma70 is implicit (in the biases). Small RNAs, ppGpp and other proteins are
   excluded.
2. **Edges.** 7,440 TF and sigma factor interactions. 20 without a sign are dropped. All
   evidence levels are kept. Dual-sign interactions get + or - at random once (seed 0).
3. **TF nodes.** Each TF is one node, including complexes that share a gene with another
   TF. A TF with several genes takes its inputs from the one with the most regulators.
   Eight subunit genes that are not designated for any node are dropped.
4. **Output nodes.** Genes encoding no TF or sigma factor, with at least one regulator
   (2,654 genes). Genes in one operon with identical regulators and signs are identical in
   the model and are merged, giving 1,833 output nodes. Each counts once in the fitness.
5. **Feedforward order.** 146 self-loops removed, then 33 edges that break all cycles: the
   exact optimum keeping edges into sigma factors where possible, then the fewest edges,
   then the fewest strong or confirmed ones (24 strong or confirmed, 9 weak). 4,931 edges
   remain, in 23 levels.
6. **Signals.** One signal per effector molecule, shared by the TFs that sense it; one per
   TF known through its phosphorylated form; one per sigma factor. 143 signals act on 132
   nodes through 161 links. Two signals whose sensors (YebK, AlaS) regulate nothing are
   removed, and signals acting on the same nodes with the same (or all opposite) signs are
   merged, leaving 123 signals on 130 nodes through 141 links. Duplicate names were merged and eight well-known missing
   sensors added (`data/curated/sensor_table.tsv` gives the source of each link).

## Result

2,081 nodes (242 TFs, 6 sigma factors, 1,833 outputs); output in-degree median 2, mean
2.4; n_eff = 204 TFs (210 with sigma factors); 47 output nodes have no signal upstream.

## Known simplifications

- Feedback and autoregulation are removed, so the original loops are absent.
- A TF has one activity, so TFs that switch role on binding a ligand are not represented.
- Many TFs have no recorded signal and respond only through their regulators.
- Dual signs are random; sensor signs follow RegulonDB and were checked only for molecules
  shared by several TFs.

## Reproduce

```bash
python scripts/build_sensor_table.py   # data/curated/sensor_table.tsv
python scripts/build_network.py        # data/processed/
python scripts/make_network_figure.py  # results/figures/network_overview.*
```

Load with `grnnn.network.load_network("data/processed")`; file formats are in
`data/processed/README.md`.
