# Pilot log

Choices made during the unsupervised pilot runs, for Robert to review. They are provisional
and NOT decisions: DECISIONS.md and SPEC.md are unchanged by them unless approved.

## To do later

- Redraw the network figure so it reads as a sparse neural network (layers as columns,
  signals as inputs, outputs as one final layer).

## Choices to review

| # | Choice | Reason | How to undo |
| --- | --- | --- | --- |
| 1 | D1 layers recomputed inside the 24-regulator subnetwork (11 layers) | Layer = longest path within the network being simulated | Keep the full network's levels in `build_d1` |
| 2 | Weights stored as (N, R), not (N, N): outputs regulate nothing | Saves memory; same convention W[target, source] | Pad with zero columns |
| 3 | Base seeds are multiples of 100 | Seed + offset would otherwise collide between neighboring base seeds (0 + 1 = 1 + 0) | Any other spacing above 8 |
| 4 | Pilot settings: delta/tau = 2, gamma = 0.5; K = 8 (modes 1, 2), 64 (mode 3), 24 (D1) | Below and around the predicted capacities | Edit `scripts/pilots.py` |
| 5 | Learning rates searched on a factor-2 grid, 3,000 steps, from large to small | Keeps the search affordable | Edit `pilot2` |
| 6 | Pilot 3 stops a run once mean log F > -0.5 | The check only asks whether it is fit | Remove `target=-0.5` |
| 7 | Pilots write JSON summaries in `results/summaries/pilots/`, not full `runs/` folders | Run-folder logging belongs to the experiments module, not written yet | Rerun through that module |
| 8 | Pilot runs use one realization (seed 0) | Pilots only set scales | Add seeds |
| 9 | Processed D1 network stored in `data/processed/d1/` | Same format as the full network | Move the folder |
| 10 | "Typically differ by more than 10%" in pilot 5 read as median relative error | The spec does not define "typically" | Also reported: fraction above 10% |
| 11 | Learning rates must pass the halving check: distance moved in W and b at matched progress within 10% of the half-rate run, at two or more checkpoints | The 100-step rule alone let through rates that blew up inside the first window (one step lost 44 in log F) | `agrees` in `scripts/pilots.py` |
| 12 | Pilot 3 halves the rate (up to 5 times) and records it if a run diverges | One rate per mode may not suit every K | `pilot3` |

## Results

### Pilot 7 (estimator): passed
Tests in `tests/test_core.py`: zero noise equals the L2 formula, agreement with brute-force
Monte Carlo on a tiny network, and with the Gaussian closed form at small noise. My first
version of that last test failed because its reference left out the mean shift
sigma^2 x''/2; I corrected the reference and used a smaller sigma (0.003) instead of
loosening the tolerance.

### Pilot 1 (weight scale): c = 0.7 confirmed
`pilot1.json`: at 0.7, 1.2% saturated, median spread 0.014, lowest mean x -3.6; at 0.8 the
lowest is -6.0, below the -5 rule.

### Pilot 6 (SSWM speed and precision): keep float64 on CPU
`pilot6.json`: 5.1 ms per SSWM step on CPU in float64, 4.4 in float32; 24 and 14 ms on the GPU
(float32, float64). float32 gains have a median relative error of 1e-6, at most 1.5%.

### Targets
At delta/tau = 2, gamma = 0.5, about 14% of targets are clipped and the realized
delta^2 gamma / tau^2 is about 1.6, not 2.
