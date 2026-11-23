# grn-nn: the *E. coli* regulatory network as a neural network

Course project (ML/AI). We map the transcriptional regulatory network of *E. coli*
(from RegulonDB) onto a sparse feedforward neural network and train it on synthetic
environments, comparing machine-learning updates (mini-batch gradient descent) with an
evolutionary process (strong-selection weak-mutation, SSWM).

Questions:

- **D1.** Does updating one parameter at a time (SSWM) find different solutions than
  updating all at once (gradient descent)?
- **D2.** How many environments can the network fit at once, and how does this depend on
  whether the wiring and the signs of regulation may change?
- **D3.** How does the network use evolvable noise during adaptation, below and above
  capacity?
- **D4.** Does what it learns generalize to new, related environments?

Everything is specified in [`docs/SPEC.md`](docs/SPEC.md); decisions are logged in
[`docs/DECISIONS.md`](docs/DECISIONS.md). Conventions for working on the code (including
with Claude Code) are in [`CLAUDE.md`](CLAUDE.md).

## Setup (WSL2 / Linux)

```bash
git clone <repo-url> ~/grn-nn && cd ~/grn-nn
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the CUDA build for your driver
pip install -e ".[dev]"
pytest tests/
```

## Layout

See the "Repository layout" section of `CLAUDE.md`.
