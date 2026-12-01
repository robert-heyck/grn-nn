# CLAUDE.md — conventions for this repository

Read this file at the start of every session. The project specification is `docs/SPEC.md`
(the teacher design; its section 10 holds the results). Decisions are recorded in
`docs/DECISIONS.md`, and the running record of runs and findings in `docs/PILOT_LOG.md`.
How the network was built is in `docs/CURATION.md`; load it with
`grnnn.network.load_network("data/processed")` (formats: `data/processed/README.md`).

## What this project is

We map the *E. coli* transcriptional regulatory network (RegulonDB) onto a sparse
feedforward neural network with log-sigmoid nodes. A *teacher* network with the E. coli
wiring defines the best expression pattern for every environment; *student* networks sense
the environment's signals with error and are trained to match the teacher, by gradient
descent and by a strong-selection weak-mutation (SSWM) evolutionary process.
Three deliverables (SPEC section 2): D1 SSWM against gradient descent, D2 dense against
sparse wiring under noisy sensing, D3 evolvable noise (bet-hedging). The results are complete
(SPEC section 10; figures `results/figures/pres_*.png`).

## Who are you working with?

If `CLAUDE.local.md` exists, it names the person. If not, ask once, before any work:
"Are you Robert, Mateja or Sam?" and save the answer in `CLAUDE.local.md` (git-ignored).
Then work on that person's part (SPEC section 11) and tell them how long their runs will take
before starting them. Do not do someone else's part without that person's agreement.
Robert makes all results figures.

## Rules for working on this code

1. **The spec decides.** Every modeling choice (node model, fitness, environments,
   optimizers, metrics) is settled in `docs/SPEC.md`. Implement what it says. If the code
   needs a choice the spec does not cover, or the spec seems wrong, **stop and ask the human**
   rather than choosing silently.
2. **Changing a decision** requires the human's agreement, a one-line entry in
   `docs/DECISIONS.md` (date, decision, reason, who), and the matching edit to
   `docs/SPEC.md`, in the same commit.
3. **Do not change a public interface** (function signature, array shape, file format of the
   processed network or of the result files) without updating every caller.
4. **Comment everything.** The code is turned in for a course. Every function gets a
   docstring stating what it computes, its arguments and returns **with shapes and units**.
   Comment every non-obvious line. Prefer clear code over clever code.
5. **Test every interface** (`pytest tests/`). Run the tests before every commit.
6. **No silent fallbacks.** If something is out of range (e.g. a non-finite fitness, a cycle
   in the network), raise an error with a clear message.
7. **Record what was run.** New runs and what they showed go in `docs/PILOT_LOG.md`, with the
   tag of the runs and the script that summarizes them.

## Environment

- WSL2 + VS Code. Keep the repository in the Linux file system (e.g. `~/grn-nn`),
  not under `/mnt/c` (much slower).
- Python 3.11 or later, virtual environment in `.venv/` (git-ignored).
  Setup: `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`.
- PyTorch with CUDA (Robert's machine: NVIDIA GTX 1660 Ti). Install the CUDA build of
  PyTorch following pytorch.org, then check `python -c "import torch; print(torch.cuda.is_available())"`.
- The GPU can become unavailable to WSL after the laptop sleeps ("GPU access blocked by the
  operating system"); `wsl --shutdown` from Windows restores it. Long GPU runs should use
  `pilot_teacher.py d23 --ckpt_every 200`, which continues an interrupted run from its saved state.

## Repository layout

```
CLAUDE.md, README.md, pyproject.toml
docs/            SPEC.md, DECISIONS.md, PILOT_LOG.md, PILOT_LOG_v1.md (earlier design), CURATION.md
data/raw/        RegulonDB files exactly as downloaded (version and date in data/raw/README.md)
data/curated/    the sensor table
data/processed/  network files produced by scripts/build_network.py (full network, and d1/)
src/grnnn/       the package: network.py, model.py, fitness.py, train_gd.py, sswm.py
                 (envs.py, metrics.py, runs.py belong to the earlier design; the final runs do not use them)
scripts/         pilot_teacher.py (all training runs), pilot_*.py (summaries), make_*.py (figures, viewer, video)
tests/           pytest tests
results/         summaries/ (JSON), figures/, viewer/ — committed
runs/            raw run outputs and trained networks — git-ignored, never committed
```

## Conventions

### Units and model (SPEC sections 5 and 6)
- Node values are **natural-log concentrations relative to the reference state** (all biases
  zero, all signals zero): regulator `a_hat = log(2 sigmoid(h)) + log(2 sigmoid(u))`, output
  `x_hat = log(2 sigmoid(h))`. Set `grnnn.model.CENTERED = True` (done by `pilot_teacher.py`);
  outputs then carry a constant offset that cancels in every fitness.
- Use `torch.nn.functional.logsigmoid` (numerically stable), never `log(sigmoid(h))`.
- Fitness: without noise `log F_e = -||x_out - theta_e||^2 / (2 tau^2)`; with noise the mean over
  individuals of the Gaussian factor (Gauss-Hermite over output noise, sampled regulator noise).
  `log F` of a run = mean over environments; loss = `-log F`.
- Tolerance: `tau^2 = 1.5` in the full network; in the D1 network `tau^2 = S^2 / 100`.
  `tau_g = tau / sqrt(number of outputs)` is only a reporting unit.

### Weight matrices and shapes
- **`W[i, j]` = weight of regulator `j` acting on node `i`** (row = target, column = source).
- Nodes are stored in one fixed **topological order** taken from the processed network file:
  every regulator comes before its targets; output genes come last.
- Every weight matrix has a fixed 0/1 `mask` of allowed edges; the effective weight is
  `W * mask`. The sparse wiring is `make_structure(net, 2)`, the dense one `make_structure(net, 3)`;
  they differ only in the mask.
- Batch dimensions come first: node values have shape `(K, S, N)` = (environments, noise
  samples, nodes); without noise, `(K, N)`.
- Sensor weights `W_bar[i, k]` = weight of signal `k` on node `i`'s activity term.

### Precision and devices
- D2 and D3 runs: float32 on the GPU. D1 runs: float64 on the CPU, two threads per run.

### Random numbers
- Never use the global RNG; every stream has its own generator. In `scripts/pilot_teacher.py`
  one `--seed` fixes: teacher and signal groups and noise factors (seed), environment draws
  (seed + 1), training noise (seed + 4), student start (seed + 10, plus the start index in D1),
  D1 mini-batches (seed + start + 6, plus 1000 per repeat). The evaluation set uses a fixed stream.
  Changing one stream must never change another.

### Runs and result files
- Every training run is one call of `scripts/pilot_teacher.py` with a `--tag`; a run already
  present in the tag's result file is skipped. D2/D3 results: `results/summaries/pilot_teacher_d23_<tag>.json`
  (+ `pilot_teacher_traj_<tag>.json` with `--fine`); D1 results: `runs/pilot_teacher/d1/` (large, not committed).
  The tags are listed in SPEC section 11 and in `docs/PILOT_LOG.md`.
- Write raw outputs only inside `runs/`. Never run simulations inside the OneDrive folder.
- To share raw runs, copy them to the shared OneDrive folder (SPEC section 11). Ask the human
  for the exact OneDrive path the first time. Never edit a copied run.

### Git
- One branch per module or task. While Robert works alone, branches are merged straight
  into `main`; once Robert says collaborators have joined, through a pull request reviewed
  by one other person. Commit messages say what changed and why.
- Never commit `runs/`, `.venv/`, large binary files, or credentials.
- Commit result summaries and figures in `results/`.

## Who does what

See SPEC section 11. Robert: D1, figures, shared code. Sam: D2. Mateja: D3.
