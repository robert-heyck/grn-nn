# CLAUDE.md — conventions for this repository

Read this file at the start of every session. The full project specification is
`docs/SPEC.md`; the running record of decisions is `docs/DECISIONS.md`.
A proposed replacement of the specification, `docs/SPEC_v2.md` (teacher design, piloted in
`docs/PILOT_LOG.md`), awaits Robert's review; `docs/SPEC.md` stays in force until he confirms it.
How the initial network was built is in `docs/CURATION.md`; load it with
`grnnn.network.load_network("data/processed")` (formats: `data/processed/README.md`).

## What this project is

We map the *E. coli* transcriptional regulatory network (RegulonDB) onto a sparse
feedforward neural network with log-sigmoid nodes, and train it on synthetic
environments with mini-batch gradient descent and with a strong-selection
weak-mutation (SSWM) evolutionary process. Four deliverables (SPEC section 2):
D1 SSWM vs gradient descent, D2 capacity, D3 evolvable noise, D4 generalization.

## Who are you working with?

If `CLAUDE.local.md` exists, it names the person. If not, ask once, before any work:
"Are you Robert, Mateja or Sam?" and save the answer in `CLAUDE.local.md` (git-ignored).
Then work on that person's part (SPEC section 11, who does what, with estimated run times)
and tell them how long their runs will take before starting them. Do not do someone
else's part without that person's agreement. Robert makes all results figures.

## Rules for working on this code

1. **The spec decides.** Every modeling choice (node model, fitness, environments,
   optimizers, modes, metrics) is settled in `docs/SPEC.md`. Implement what it says.
   If the code needs a choice the spec does not cover, or the spec seems wrong,
   **stop and ask the human** rather than choosing silently.
2. **Changing a decision** requires the human's agreement, a one-line entry in
   `docs/DECISIONS.md` (date, decision, reason, who), and the matching edit to
   `docs/SPEC.md`, in the same commit.
3. **Do not change a public interface** (function signature, array shape, file
   format of the processed network or run outputs) without updating the spec and
   every caller.
4. **Comment everything.** The code is turned in for a course. Every function gets a
   docstring stating what it computes, its arguments and returns **with shapes and
   units**, and which SPEC section it implements. Comment every non-obvious line.
   Prefer clear code over clever code.
5. **Test every interface** (`pytest tests/`). Run the tests before every commit.
6. **No silent fallbacks.** If something is out of range (e.g. a non-finite fitness,
   a cycle in the network), raise an error with a clear message.

## Environment

- WSL2 + VS Code. Keep the repository in the Linux file system (e.g. `~/grn-nn`),
  not under `/mnt/c` (much slower).
- Python 3.11, virtual environment in `.venv/` (git-ignored).
  Setup: `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`.
- PyTorch with CUDA (Robert's machine: NVIDIA GTX 16-series). Install the CUDA build of
  PyTorch following pytorch.org, then check `python -c "import torch; print(torch.cuda.is_available())"`.
- Consumer GTX GPUs are slow in float64; see SPEC pilot 6 before running SSWM in float64 on GPU.

## Repository layout

```
CLAUDE.md, README.md, pyproject.toml
docs/            SPEC.md, DECISIONS.md
data/raw/        RegulonDB files exactly as downloaded (record version + date in data/raw/README.md)
data/processed/  network file produced by the data module (the single input to everything else)
src/grnnn/       the package (network.py, model.py, fitness.py, train_gd.py, sswm.py, envs.py, metrics.py)
configs/         one YAML file per planned run or sweep
scripts/         run_sweep.py, summarize.py, make_figures.py
tests/           pytest tests
results/         summaries/ (small CSV/JSON) and figures/ — committed
runs/            raw run outputs — git-ignored, never committed
```

## Conventions

### Units and constants (SPEC sections 5–6)
- Node values `x` are **natural-log concentrations in units of the binding threshold**.
- `beta = ln(10)` for every node. Node map: `x = beta + logsigmoid(h)`; use
  `torch.nn.functional.logsigmoid` (numerically stable), never `log(sigmoid(h))`.
- Fitness width: `tau = tau_g * sqrt(N_out)` with `tau_g = 0.3`. Zero-noise
  `log F_e = -||x_out - theta_e||^2 / (2 tau^2)`; total `log F = mean_e log F_e`; loss `= -log F`.
- Fit criterion: mean `log F > -0.5`.

### Weight matrices and shapes
- **`W[i, j]` = weight of regulator `j` acting on node `i`** (row = target, column = source).
  Note: the old `two_layer_model.py` stored `M` as (source, target), the transpose.
  Do not copy its index conventions without converting.
- Nodes are stored in one fixed **topological order** taken from the processed network
  file: every regulator comes before its targets; output genes come last.
- Every weight matrix has a fixed 0/1 `mask` of allowed edges; the effective weight is
  `W * mask`. Modes 1–3 differ only in the mask (and mode 1's sign clipping).
- Batch dimensions come first: node values have shape `(K, S, N)` = (environments,
  noise samples, nodes); without noise, `(K, N)`.
- Sensor weights `W_bar[i, k]` = weight of signal `k` on node `i`'s activity term.

### Precision and devices
- float32 for gradient descent, float64 for SSWM (unless pilot 6 says otherwise).
- Write device-agnostic code (`device` argument), defaulting to CUDA when available.

### Random numbers
- Never use the global RNG. Every random stream has its own `torch.Generator`
  (or `numpy.random.Generator`) seeded from the run's base seed plus a fixed offset:

  | stream | offset |
  | --- | --- |
  | dual-sign assignment (data module) | 0 |
  | environment signals | 1 |
  | environment targets (v-hat, epsilon) | 2 |
  | initialization perturbation (D1 baselines) | 3 |
  | training noise draws | 4 |
  | evaluation noise draws | 5 |
  | mini-batch sampling | 6 |
  | SSWM mutations and selection | 7 |
  | D1 output sampling (data module) | 8 |

  Changing one stream must never change another.

### Configs and run outputs
- Every run is fully defined by one YAML config (network file, mode, delta/tau, gamma,
  K, seeds, optimizer settings). The config is copied into the run's output folder.
- Output folder: `runs/<config-hash>_seed<seed>/` containing `config.yaml`,
  `scalars.csv` (one row per step or fixation), `snapshots/` (parameter tensors at the
  times given in SPEC section 9, Logging).
- Write outputs only inside `runs/`. Never run simulations inside the OneDrive folder.
- To share a **finished** run, copy it to the shared OneDrive folder, under the folder of
  the person's deliverable (SPEC section 11):
  `rsync -a runs/<name>/ "/mnt/c/Users/<you>/OneDrive.../grn-nn-runs/D<k>/<name>/"`.
  Ask the human for the exact OneDrive path the first time. Never edit a copied run.

### Git
- One branch per module or task. While Robert works alone, branches are merged straight
  into `main`; once Robert says collaborators have joined, through a pull request reviewed
  by one other person. Commit messages say what changed and why.
- Never commit `runs/`, `.venv/`, large binary files, or credentials.
- Commit small result summaries and figures in `results/`.

## Who does what

See the table in SPEC section 11. Robert: D1, figures, shared code. Sam: D2. Mateja: D3.
D4: whoever finishes first, Robert by default.
