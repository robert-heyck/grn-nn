# grn-nn: the *E. coli* gene regulatory network as a neural network

Code and data for the course project report. We map the gene regulatory network (GRN) of *E. coli* (from RegulonDB:
123 signals, 248 regulators, and 1,833 output genes) onto a sparse feedforward neural network with log-sigmoid nodes,
and train it on synthetic environments.

A **teacher** network with the *E. coli* wiring defines the best expression pattern for each environment. **Student**
networks sense the environment's signals with error and are trained to match the teacher, by gradient descent and by
an evolutionary process that fixes one mutation at a time (strong-selection, weak-mutation; SSWM). The report has
three parts:

- **D1.** SSWM against gradient descent.
- **D2.** A densely wired network against the sparse *E. coli* wiring, when signals are sensed with error.
- **D3.** The same with evolvable noise in gene expression (bet hedging).

## Quick check (about 5 minutes, no GPU needed)

Everything below runs from this folder. Python 3.11 or later is required. It was tested on Linux (WSL2) with
Python 3.12, from a fresh install following the steps below (PyTorch 2.15, CPU build), and with the installation used
for the reported runs (PyTorch 2.5.1, CUDA build).

**1. Install** (about 2 minutes; the CPU build of PyTorch is enough for every check here):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

**2. Run the three checks:**

| Check | Command | Time | What it checks | Expected |
| --- | --- | --- | --- | --- |
| Tests | `pytest tests/` | 15 s | every interface: network files, node model, fitness, gradient descent, SSWM | `53 passed` |
| Demo | `python scripts/demo.py` | 2 min | trains a sparse and a dense network from scratch and tests the main result of D2 | last line `RESULT: as expected` |
| Figures | `python scripts/make_paper_figures.py` | 20 s | redraws Figures 2 to 4 of the report from the stored results | new files in `paper/figures/`, identical to the report's figures |

The tests may end with one or two lines starting with `HighsMipSolverData`. They are printed by the optimization
library that the network-building test uses and do not indicate a problem.

**The demo in more detail.** `scripts/demo.py` builds a teacher, then trains the two wirings from the same start on
noisily sensed signals, once with independent signals (`c = 0`) and once with correlated signals (`c = 0.7`). The
numbers are log fitness (0 is a perfect match to the teacher; higher is better). It prints:

```
    c   sparse    dense  dense - sparse    reported at 4,000 steps (sparse, dense, difference)
  0.0   -32.92   -33.83           -0.91    -30.8, -31.1, -0.3
  0.7   -33.06   -24.72            8.34    -31.2, -22.8, +8.4
RESULT: as expected (dense ahead only with correlated signals)
```

The demo uses 1,000 training steps where the reported runs use 4,000, so its values are a few units lower than the
reported ones; the difference between the two wirings is the result. Options: `--steps 4000` gives the reported
length (about 6 minutes on a CPU), `--noise` adds the runs with evolvable noise (D3; more than 10 minutes on a CPU), and `--seed` changes the
teacher.

## Which script makes which figure

Every figure is drawn from result summaries stored in `results/summaries/` (JSON), so it can be redrawn without
training anything.

| Figure of the report | File | Drawn by | Read from (`results/summaries/`) | Summary written by |
| --- | --- | --- | --- | --- |
| Fig. 1 (network picture) | `paper/figures/fig0_network.png` | one frame of the video made by `make_viewer_video.py` | `data/processed/` | (none) |
| Fig. 2 (D1) | `paper/figures/fig1_d1.png` (both methods on 16 environments per step); `fig1_d1_all_environments.png` (on all 96) | `make_paper_figures.py` | `pilot_teacher_d1_talk.json` | `pilot_d1_talk.py` * |
| Fig. 3 (D2) | `paper/figures/fig2_d2.png` | `make_paper_figures.py` | `pilot_teacher_traj_tj100.json`, `pilot_teacher_traj_tjp100.json`, `pilot_teacher_shared_start.json` | `pilot_teacher.py` (training runs), `pilot_shared_start.py` |
| Fig. 4 (D3) | `paper/figures/fig3_d3.png` | `make_paper_figures.py` | `pilot_teacher_traj_tj100.json`, `pilot_teacher_shared_start.json`, `pilot_teacher_gene_panel.json` | `pilot_teacher.py`, `pilot_shared_start.py`, `pilot_gene_panel.py` * |

All scripts are in `scripts/`. The numbers quoted in the report for the pooling ablation are in
`pilot_teacher_pooling_edges.json` (written by `pilot_pooling_edges.py` *) and
`pilot_teacher_pooling_threshold.json` (written by `pilot_pooling_threshold.py` *). The theoretical predictions of D3
are computed by `pilot_theory.py`.

\* These four scripts read the raw training runs and the trained networks, which are too large to include (about
1.1 GB) and are available on request. Their outputs are included, so every figure and number can be checked without
them. Everything else runs from this folder alone.

The slides of the presentation (`results/figures/pres_*.png`) are drawn by `make_pres_figures.py` from the same
summaries; the figures of the report are the same panels, arranged one figure per part.

## Running the training yourself

Every training run is one call of `scripts/pilot_teacher.py`. For example, one condition of D2 and D3 (about 10
minutes on a laptop GPU, longer on a CPU), and one run of D1:

```bash
python scripts/pilot_teacher.py d23 --tag test --seed 100 --steps 4000 --noise_lr 0.03 --c 0.7 --alpha 1.0 --dense_start sparse
python scripts/pilot_teacher.py d1 --tag test_gd --method gd --K 96 --steps 400000 --target -0.3 --inits 0
```

Results go to `results/summaries/pilot_teacher_d23_test.json` and to `runs/pilot_teacher/`. For the GPU, install
the CUDA build of PyTorch from pytorch.org in place of the CPU build above. The commands and tags of all reported
runs are in `docs/SPEC.md`, section 11; the complete set took about 20 hours on a laptop with one GPU.

The network itself is rebuilt from the RegulonDB files with `python scripts/build_network.py` (it rewrites
`data/processed/`).

## What is in this folder

```
README.md        this file
pyproject.toml   package definition and dependencies
src/grnnn/       the package
                   network.py    builds and loads the network from the RegulonDB files
                   model.py      the node model and the forward pass
                   fitness.py    fitness, with and without noise in gene expression
                   train_gd.py   gradient descent
                   sswm.py       the SSWM evolutionary process
                   envs.py, metrics.py, runs.py   an earlier design; tested, but not used by the reported results
scripts/         pilot_teacher.py   all training runs (teacher, students, environments)
                 demo.py            the two-minute check described above
                 pilot_*.py         summaries of the runs (results/summaries/)
                 make_*.py          figures, the interactive viewer, and the video
                 build_network.py, build_sensor_table.py   build data/processed/ and data/curated/
tests/           pytest tests
data/raw/        RegulonDB 14.5.1 files exactly as downloaded (data/raw/README.md lists them)
data/curated/    sensor_table.tsv: which regulator senses which signal, with the source of each link
data/processed/  the network used by the code (data/processed/README.md gives the formats)
results/         summaries/ (JSON results of all runs), figures/, viewer/
paper/figures/   the figures of the report
docs/            working documents (see below)
```

`results/viewer/index.html` is an interactive picture of the network (serve the folder with
`python -m http.server` and open it in a browser), and `results/viewer/network_signals_small.mp4` is a 20-second
animation of signals entering the network.

**Working documents.** These were written while the project was carried out and are more detailed than the report:

| File | Contents |
| --- | --- |
| `docs/SPEC.md` | the model, the experiments, and the results (section 10), with all parameter values |
| `docs/PILOT_LOG.md` | every set of runs in order, with tables, caveats, and corrections |
| `docs/DECISIONS.md` | the decisions made and their reasons |
| `docs/CURATION.md` | how the network was built from RegulonDB |
| `docs/PILOT_LOG_v1.md` | runs of an earlier design that was abandoned |
| `CLAUDE.md` | coding conventions (units, array shapes, random number streams); the code was written with Claude Code, which reads this file |
