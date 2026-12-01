# grn-nn: the *E. coli* regulatory network as a neural network

Course project (ML/AI). We map the transcriptional regulatory network of *E. coli* (from
RegulonDB: 123 signals, 248 regulators, 1,833 output genes) onto a sparse feedforward neural
network with log-sigmoid nodes, and train it on synthetic environments.

A **teacher** network with the E. coli wiring defines the best expression pattern for each
environment. **Student** networks sense the environment's signals with error and are trained to
match the teacher, by gradient descent and by an evolutionary process that fixes one mutation at
a time (strong-selection weak-mutation, SSWM).

## Questions and findings

**D1. Does the update rule change the solution found?** Only through the size of mutations.
With large mutations two SSWM runs from the same start end at different networks, while
gradient descent always ends at the same one. As mutations shrink, SSWM ends where gradient
descent ends (weight correlation 0.98 at the smallest size).

![D1](results/figures/pres_d1_minibatch_2.png)

**D2. When does a densely wired network do better than the sparse E. coli wiring?** When
signals are sensed with error *and* are correlated: the dense network's new connections pool
the signals of a group. Removing those connections (dark red) removes the advantage.

![D2](results/figures/pres_d2_1.png)

**D3. When does noise in gene expression evolve, and whom does it help?** Noise is kept when
sensing is unreliable, as bet-hedging theory predicts without a fitted parameter. The network
that can pool gains less from it.

![D3](results/figures/pres_d3_2.png)

All presentation figures are in [`results/figures/`](results/figures) (`pres_*.png`), and a
20-second animation of signals entering the network is in
[`results/viewer/network_signals_small.mp4`](results/viewer/network_signals_small.mp4).
`results/viewer/index.html` is an interactive version (serve the folder with
`python -m http.server` and open it in a browser).

## Where to read more

| File | Contents |
| --- | --- |
| [`docs/SPEC.md`](docs/SPEC.md) | the model, the experiments, and the results (section 10) |
| [`docs/PILOT_LOG.md`](docs/PILOT_LOG.md) | every set of runs in order, with tables, caveats and corrections |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | decisions and their reasons |
| [`docs/CURATION.md`](docs/CURATION.md) | how the network was built from RegulonDB |
| [`CLAUDE.md`](CLAUDE.md) | conventions for working on the code (also with Claude Code) |

## Setup (WSL2 / Linux)

```bash
git clone git@github.com:robert-heyck/grn-nn.git ~/grn-nn && cd ~/grn-nn
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the CUDA build for your driver
pip install -e ".[dev]"
pytest tests/
```

## Reproducing the figures

The result summaries behind every figure are committed, so the figures can be redrawn without
training anything:

```bash
python scripts/make_pres_figures.py        # results/figures/pres_*.png
```

Three summary scripts need the raw runs and trained networks, which are too large for git
(about 1.1 GB; ask Robert for the shared folder): `pilot_d1_talk.py`, `pilot_gene_panel.py`
and `pilot_pooling_edges.py`. Their outputs are committed. New training runs are made with
`scripts/pilot_teacher.py`; the commands and the tags of all existing runs are in SPEC section 11
and in the pilot log. On a laptop GPU one D2 run takes about 2 minutes and one D3 run about 7.

## Layout

See the "Repository layout" section of `CLAUDE.md`.
