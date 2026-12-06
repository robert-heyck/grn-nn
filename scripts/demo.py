"""Quick end-to-end test of the main D2 result: a few minutes on a laptop CPU, no GPU and no saved runs needed.

Trains a sparse student (E. coli wiring) and a dense student from the same start, on noisily sensed signals
(alpha = 1), once with independent signals (c = 0) and once with correlated signals (c = 0.7), and prints their final
log fitness on 256 new environments. Expected: the dense student is clearly ahead with correlated signals and not with
independent ones (report, Sec. IV B; docs/SPEC.md section 10, D2).

The runs use the same code and settings as the reported ones (scripts/pilot_teacher.py, seed 100) except for the
number of steps (default 1,000 instead of 4,000), so the values are a few units below the reported ones; with
--steps 4000 they should match the reported values to within about 3 (a CPU and a GPU draw different environments).
Nothing is written to disk.
Usage (from the repository root): python scripts/demo.py [--steps 1000] [--seed 100] [--noise]
  --noise: also train both students with evolvable noise (D3) and print the gain from noise (about 3 times slower).
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_teacher as P
from grnnn.model import make_structure
from grnnn.network import load_network

# reported values (4,000 steps, GPU, seed 100): final log F of (sparse, dense) without evolvable noise at alpha = 1
REPORTED = {0.0: (-30.8, -31.1), 0.7: (-31.2, -22.8)}
LR = {"sparse": 0.01, "dense": 0.001}  # Adam step sizes (docs/SPEC.md section 8)

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=1000)
    a.add_argument("--seed", type=int, default=100)
    a.add_argument("--noise", action="store_true")
    args = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_network(P.ROOT / "data/processed")
    st = {"sparse": make_structure(net, 2, device=dev), "dense": make_structure(net, 3, device=dev)}
    teacher = P.make_teacher(st["sparse"], args.seed, 0.5)
    print(f"device {dev}; {st['sparse'].n_signals} signals, {st['sparse'].n_reg} regulators, {st['sparse'].n_out} output nodes; "
          f"connections: sparse {int(st['sparse'].mask.sum()):,}, dense {int(st['dense'].mask.sum()):,}")
    rows, t0 = [], time.time()
    for c in (0.0, 0.7):
        env = P.Environments(st["sparse"].n_signals, c, 1.0, args.seed, dev, torch.float32)
        final = {}
        for noise in ((0, 1) if args.noise else (0,)):
            for wiring in ("sparse", "dense"):
                start = P.make_student(st[wiring], args.seed + 10)
                start["W"] = start["W"] * st["sparse"].mask  # shared start: zero on every connection E. coli does not have
                env.gen.manual_seed(args.seed + 1)           # every run trains on the same sequence of environments
                print(f"training: c = {c}, {wiring}, {'with' if noise else 'without'} evolvable noise ...", flush=True)
                _, history, _ = P.train_student(start, teacher, st[wiring], st["sparse"], env, math.sqrt(1.5), args.steps,
                                                LR[wiring], args.seed, noise, lambda text: None, noise_lr=0.03)
                final[wiring, noise] = history[-1][1]
        rows.append((c, final))
    print(f"\nfinal log F on 256 new environments, alpha = 1, {args.steps} steps ({time.time() - t0:.0f} s)")
    print(f"{'c':>5} {'sparse':>8} {'dense':>8} {'dense - sparse':>15}    reported at 4,000 steps (sparse, dense, difference)")
    for c, f in rows:
        s, d = f["sparse", 0], f["dense", 0]
        rs, rd = REPORTED[c]
        print(f"{c:5} {s:8.2f} {d:8.2f} {d - s:15.2f}    {rs:.1f}, {rd:.1f}, {rd - rs:+.1f}" if args.seed == 100 else f"{c:5} {s:8.2f} {d:8.2f} {d - s:15.2f}")
    if args.noise:
        print("\ngain in log F from evolvable noise (run with noise minus run without)")
        for c, f in rows:
            print(f"  c = {c}: sparse {f['sparse', 1] - f['sparse', 0]:+.2f}, dense {f['dense', 1] - f['dense', 0]:+.2f}")
    ok = (rows[1][1]["dense", 0] - rows[1][1]["sparse", 0] > 2.0) and (abs(rows[0][1]["dense", 0] - rows[0][1]["sparse", 0]) < 2.0)
    if args.steps < 1000:
        print("\nnote: fewer than 1,000 steps; the dense student has not converged, so the check below may fail")
    print("\nRESULT:", "as expected (dense ahead only with correlated signals)" if ok else "NOT as expected")
    sys.exit(0 if ok else 1)
