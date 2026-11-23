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
| 13 | Pilot 4 compares at equal step budgets (10,000; 1,500 with noise), not at convergence; mode 3 uses K = 256 as a stand-in for "near capacity"; the D3 setting is mode 2, K = 16 | Runs did not converge in the available time and capacity is not measured yet | `pilot4` |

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

### Pilot 5 (SSWM linearity): passes early, FAILS late; needs a decision
D1, mode 3, K = 24, delta/tau = 2, gamma = 0.5 (`pilot5.json`, `pilot5b.json`). Median
relative error between actual and predicted gain, sigma_m = 0.05 / 0.025 / 0.0125:

| progress p | fixations | median error | share of mutations that are beneficial (0.05) |
| --- | --- | --- | --- |
| 0 | 0 | 0.024 / 0.014 / 0.007 | 46% |
| 0.25 | 1,096 | 0.036 / 0.021 / 0.009 | 49% |
| 0.50 | 3,598 | 0.17 / 0.08 / 0.05 | 40% |
| 0.75 | 49,815 | 0.93 / 0.46 / 0.23 | 27% |
| 0.90 | 115,963 | 1.92 / 0.93 / 0.48 | 15% |

The 10% rule holds to about p = 0.25-0.5 only. Later gradients shrink, so curvature
dominates and halving sigma_m once does not help. 40 minutes gave 286,472 fixations,
reaching mean log F = -0.055, still improving, so D1 mode-3 capacity exceeds 24.

### Pilot 2, first pass: INVALID
Kept as `pilot2_firstpass_invalid.json`. Rates passed the 100-step rule but failed the halving
check, and pilot 3 diverged with one of them. Do not use.

### Pilot 2 (learning rate, second pass)
`pilot2.json`, 3,000 steps, delta/tau = 2, gamma = 0.5. A rate must pass the 100-step rule and
the halving check (item 11).

| Setting | Rate | Mean log F after 3,000 steps |
| --- | --- | --- |
| full, mode 1, K = 8 | 0.125 | -0.760 |
| full, mode 2, K = 8 | 0.125 | -0.758 |
| full, mode 3, K = 64 | 0.0039 | -0.795 |
| D1, mode 3, K = 24 | 0.0625 | -0.724 |

Larger rates often got further in 3,000 steps (D1 at 0.5: -0.319) but failed the halving check,
so they follow different trajectories. None of these runs had converged. Each rate was
chosen at one K and one realization.

### Pilot 3 (gamma = 0): passed
`pilot3.json`: modes 1, 2 and 3 all reach mean log F > -0.5 at K = 1, 16 and 128 (769, 763, 765
steps in modes 1 and 2; 221-222 in mode 3). No divergence. About 14% of targets are clipped,
so the realized delta/tau is 1.81, not 2. Runs stop at the criterion, so this shows they are
fit, not how far they could go.

### Pilot 4 (Adam): Adam ahead everywhere at equal steps; needs a decision
`pilot4.json`. Equal step budgets (10,000; 1,500 for D3), not convergence. Plain uses pilot
2's single rate; Adam's column is the best of four rates, picked on this same result, so it
is tuned more than plain gradient descent.

| Setting | Plain | Best Adam (rate) | Other Adam rates |
| --- | --- | --- | --- |
| full, mode 1, K = 4 | -0.611 | -0.312 (0.01) | -0.313 to -0.324 |
| full, mode 3, K = 256 | -0.793 | -0.321 (0.003) | -0.345, -0.352; at 0.03 it got stuck at -9.5 |
| D3 noise, mode 2, K = 16 | -0.906 | -0.593 (0.03) | -0.606 to -0.725 |

Adam passes the spec's 0.05 margin in all three settings, but plain gradient descent was still
improving, slowly, so a converged comparison has not been made. Wall-clock time per step was
the same. Plain gradient descent never reached -0.5 in mode 1 (K = 4) or mode 3 (K = 256); Adam
did, in 150-1,729 and 1,364-2,597 steps (excluding the stuck run).

D3: the training ESS stayed at 1.0 of S, so in 1,500 steps the noise had almost no effect on
the fitness estimate.

Mode 3 is fit at K = 256 with Adam, so capacity at these settings is above 256.
