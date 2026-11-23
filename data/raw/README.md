# Raw RegulonDB data

Files here are exactly as downloaded from RegulonDB (https://regulondb.ccg.unam.mx,
"Releases and Downloads"). Do not edit them; all processing happens in the data module
and writes to `data/processed/`.

| File | Contents | RegulonDB version | Download date |
| --- | --- | --- | --- |
| NetworkRegulatorGene.tsv | Regulator -> gene edges (sign, confidence) | 14.5.1 (2026-11-11) | 2026-11-22 |
| TFSet.tsv | TFs: coding genes, conformations, effectors | 14.5.1 (2026-11-11) | 2026-11-22 |
| NetworkSigmaGene.tsv | Sigma factor -> gene edges | 14.5.1 (2026-11-11) | 2026-11-22 |
| GeneProductSet.tsv | All genes and their products | 14.5.1 (2026-11-11) | 2026-11-22 |
| OperonSet.tsv | Operons and their genes | 14.5.1 (2026-11-11) | 2026-11-22 |
| TUSet.tsv | Transcription units (operon, promoter, terminator) | 14.5.1 (2026-11-11) | 2026-11-22 |
| NetworkRegulatorConfGene.tsv | Regulator edges by active conformation | 14.5.1 (2026-11-11) | 2026-11-22 |
| RegulatorSet.tsv | All regulators (TFs, small RNAs, ppGpp); contains TFSet | 14.5.1 (2026-11-11) | 2026-11-22 |
| RISet.tsv | All regulatory interactions, per binding site | 14.5.1 (2026-11-11) | 2026-11-22 |
| TF-RISet.tsv | TF subset of RISet | 14.5.1 (2026-11-11) | 2026-11-22 |
| NetworkRegulatorRegulator.tsv | Regulator -> regulator edges | 14.5.1 (2026-11-11) | 2026-11-22 |
| NetworkRegulatorTU.tsv | Regulator -> transcription unit edges | 14.5.1 (2026-11-11) | 2026-11-22 |
| NetworkSigmaTU.tsv | Sigma factor -> transcription unit edges | 14.5.1 (2026-11-11) | 2026-11-22 |
| EvidenceSet.tsv | Evidence code catalog | 14.5.1 (2026-11-11) | 2026-11-22 |

Cite: Salgado H, et al. RegulonDB v12.0: a comprehensive resource of transcriptional
regulation in E. coli K-12. Nucleic Acids Res. 2024;52(D1):D255-D264.
