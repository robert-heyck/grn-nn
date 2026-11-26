# Pilot log

Results of the pilot runs of 2026-11-23, for Robert to review. Nothing here is a decision:
DECISIONS.md and SPEC.md are unchanged by it. Every pilot used one random seed.

## To do later

- **REMIND ROBERT, when the results of pilots 10-12 are pushed and the repo is about to be shared: create the shared OneDrive folder first.**
- Robert: say when collaborators have joined, so pull requests resume (CLAUDE.md, Git).
- Redraw the network figure so it reads as a sparse neural network.
- Video for the presentation from the unit-signal viewer (`results/viewer/`, `scripts/make_viewer.py`): about 20 signals, sampled
  evenly over the number of output genes they move, each lighting up the network in turn. Feasible: render the frames with
  matplotlib from the same data and layout and write an MP4 or GIF (needs ffmpeg or pillow). Asked for by Robert 2026-11-25.

## Terms used below

- **log F**: mean log fitness over the K environments; 0 is perfect, "fit" means above -0.5.
- **Full network**: 242 TFs, 6 sigma factors, 1,833 outputs. **D1 network**: 18 TFs, 6 sigma
  factors, 500 outputs, 21 signals, 11 hidden layers.
- **Progress p**: 1 - log F / (initial log F); 0 at the start, 1 at a perfect fit.
- **Plain**: gradient descent with one fixed step size for all parameters. **Adam**: gradient
  descent that rescales the step of each parameter separately.
- **Target displacement, two dimensionless numbers (proposed names):**
  - D = distance of the targets from the untrained outputs, in units of tau. Without
    clipping D = delta / tau.
  - kappa = the part of that squared distance that differs between environments, in units of
    tau^2. Without clipping kappa = delta^2 gamma / tau^2. Capacity is finite only if kappa > 1.
  - Targets above the ceiling beta are set to beta (clipping), which shortens some
    displacements. **D_eff and kappa_eff** are D and kappa measured on the clipped targets.
    delta, gamma and tau themselves never change.
- **Common-shift solution**: the network learns the displacement shared by all environments
  and nothing environment-specific. Its log F is about -kappa_eff / 2 for large K.

All runs except pilots 1, 3 and 7 used D = 2, gamma = 0.5 (kappa = 2). About 14-15% of targets
were clipped, so D_eff is about 1.8 and kappa_eff about 1.6.

## Pilot 1: initial weight size c

- **Question:** which starting weight size c lets signals reach the outputs without
  saturating nodes or driving them to absurdly low concentrations?
- **Success:** under 10% of nodes saturated, 90% of responsive outputs varying by more than
  0.001 across signals, no node with mean x below -5; take the largest such c.
- **Result: passed, c = 0.7** (1.2% saturated; lowest mean x = -3.6; at c = 0.8 it is -6.0).

## Pilot 2: step size of plain gradient descent

- **Question:** how large a step size can we use while the result stays independent of the
  step size, as if we followed the gradient continuously?
- **Success, both needed:** (a) the loss, averaged over 100-step windows, never rises by more than
  1%; (b) the halving check: rerun at half the step size and compare how far W and b have
  moved from their start *when both runs have the same progress p*. The distances must agree
  within 10% at two or more values of p. If they differ, the two runs took different paths,
  so the step size is affecting the solution.
- **Result:** largest passing step size (one K each; 3,000 steps):

  | Setting | Step size | log F reached | kappa_eff / 2 |
  | --- | --- | --- | --- |
  | full, mode 1, K = 8 | 0.125 | -0.760 | 0.79 |
  | full, mode 2, K = 8 | 0.125 | -0.758 | 0.79 |
  | full, mode 3, K = 64 | 0.0039 | -0.795 | 0.79 |
  | D1, mode 3, K = 24 | 0.0625 | -0.724 | 0.78 |

- **Caution:** these runs end near the common-shift solution, so they had barely started on the
  environment-specific part. The check was therefore made mostly on the easy phase. Larger step
  sizes went further in D1 (-0.319 at 0.5) but along a different path.
- **Failed first attempt:** used (a) only. Window averages hid blow-ups in the first 100 steps
  (one step lost 44 in log F). Its file, `pilot2_firstpass_invalid.json`, must not be used.

## Pilot 3: can the optimizer fit when it must be possible?

- **Question:** with gamma = 0 all environments need the same shift, which output biases alone
  can supply. Does every mode reach it?
- **Success:** log F > -0.5 for modes 1-3 at K = 1, 16, 128.
- **Result: passed**, in 763-769 steps (modes 1, 2) and about 222 steps (mode 3). Runs stopped at
  -0.5. (D = 2; D_eff = 1.81.)

## Pilot 4: Adam or plain gradient descent

- **Question:** is plain gradient descent good enough to use outside D1?
- **Spec's rule:** switch if Adam's *final* log F is better by more than 0.05; consider switching
  if plain takes more than 10 times as long.
- **Result: not decided.** 10,000 steps (1,500 with noise) instead of running to a plateau.
  Plain had one step size (from pilot 2), Adam the best of four, chosen on this same result.

  | Setting | Plain log F | Best Adam log F | Seconds for the whole run, plain / Adam | Seconds to reach -0.5, plain / Adam |
  | --- | --- | --- | --- | --- |
  | mode 1, K = 4 | -0.611 | -0.312 | 285 / 296 | never / 4-49 |
  | mode 3, K = 256 | -0.793 | -0.321 | 360 / 367 | never / 50-94 |
  | noise, mode 2, K = 16 | -0.906 | -0.593 | 86 / 97 | never / never |

  One Adam step size (0.03) got stuck at log F = -9.5 in mode 3.
- **Reading:** in mode 3 plain sits at -0.793, matching the common-shift solution (-0.795) and
  almost flat. It may be that the untrained network responds so weakly to signals (spread
  0.014) that the gradient for the environment-specific part is tiny, so plain needs very many
  steps at 0.0039. This is a hypothesis; a longer plain run would test it.
- **Not known:** whether the noise was used in the noisy run (final noise levels were not
  saved). The *effective sample size* was monitored: the number of equally weighted noise
  draws that carry as much information as the 64 drawn. Near 64, the draws have similar
  fitness; near 1, one draw dominates and the estimate is poor. It stayed at 64, so the
  estimate was accurate. It says nothing about output-gene noise and does not show that
  the noise was unused, as an earlier summary wrongly claimed.

## Pilot 5: are SSWM mutations small enough to act like a gradient?

- **Question:** the argument that SSWM follows the gradient on average assumes that one mutation
  changes log F by (gradient) x (mutation size). Is that true for sigma_m = 0.05?
- **Test:** draw random mutations (768 at the start, 2,000 at each p below); compare the actual
  change in log F with that prediction. The *median error* is the median over mutations of
  |actual - predicted| / |predicted|: 0.1 means a typical mutation is 10% off.
- **Spec's rule:** halve sigma_m if the typical error exceeds 10% (we read "typical" as the
  median, choice 10 below).
- **Result: passes early, fails late** (D1, mode 3, K = 24, sigma_m = 0.05 / 0.025 / 0.0125):

  | p | fixations | median error | beneficial mutations at 0.05 |
  | --- | --- | --- | --- |
  | 0 | 0 | 0.02 / 0.01 / 0.01 | 46% |
  | 0.25 | 1,096 | 0.04 / 0.02 / 0.01 | 49% |
  | 0.50 | 3,598 | 0.17 / 0.08 / 0.05 | 40% |
  | 0.75 | 49,815 | 0.93 / 0.46 / 0.23 | 27% |
  | 0.90 | 115,963 | 1.92 / 0.93 / 0.48 | 15% |

- **Reading:** expected near an optimum. The actual change is g m + H m^2 / 2 (gradient g,
  curvature H, size m). As g goes to 0 the second term dominates for any fixed m.
- **Run time:** the 40 minutes were a time limit I set, not convergence. log F passed -0.5 after
  about 32,000 fixations (4.6 min; points were saved every 4,500), then crept from -0.49 to
  -0.055 over the remaining 254,000. The spec's plateau rule (an improvement below 1e-4 per 500
  fixations) was never met. When other thresholds would first have stopped the first stage:

  | Improvement per 500 fixations below | fixations | minutes | log F |
  | --- | --- | --- | --- |
  | 3e-3 | 45,500 | 6.6 | -0.41 |
  | 1e-3 | 104,000 | 14.7 | -0.19 |
  | 5e-4 | 149,000 | 20.7 | -0.13 |
  | 2e-4 | 248,000 | 34.8 | -0.07 |
  | 1e-4 (spec) | not reached | over 40 | |

## Pilot 6: SSWM speed and precision

- **Question:** CPU in double precision or GPU in single precision?
- **Result:** CPU double precision, 5.1 ms per step. CPU single: 4.4 ms, with gains up to 1.5%
  wrong. GPU: 14-24 ms; timings are rough (the first GPU run may include warm-up).

## Pilot 7: noisy-fitness estimator

- **Question:** is the estimator of SPEC section 6 implemented correctly?
- **Success:** equals the noise-free formula at zero noise, brute-force simulation on a tiny
  network, and the exact small-noise formula. **Result: passed.**

## Choices I made, for review

| # | Choice | Why |
| --- | --- | --- |
| 1 | D1 layers recomputed within its 24 regulators | A layer is the longest path in the network being run |
| 2 | Weights stored as (nodes, regulators), not (nodes, nodes) | Outputs regulate nothing |
| 3 | Base seeds are multiples of 100 | Seed + offset cannot collide between runs |
| 4 | D = 2, gamma = 0.5; K = 8 (modes 1, 2), 64 (mode 3), 24 (D1) in pilot 2 | Unknown capacity; a guess around the estimates |
| 5 | Step sizes searched by halving, 3,000 steps each | Time |
| 6 | Pilot 3 stops at log F = -0.5 | It only asks whether the criterion is reached |
| 7 | Pilots save JSON summaries, not full run folders | The run logger is not written |
| 8 | One seed per pilot | Pilots only set scales |
| 9 | D1 network stored in `data/processed/d1/` | Same format |
| 10 | Pilot 5: "typical" error = median over mutations | The spec does not define it; a mean would be dominated by mutations predicted to do almost nothing |
| 11 | Pilot 2: the halving check is required, with a 10% tolerance | See pilot 2; the 10% is my choice |
| 12 | Pilot 3 halves the step size if a run diverges | Not needed in the end |
| 13 | Pilot 4: equal numbers of steps, K = 256 as "near capacity" | Time; capacity unknown, and 256 turned out to be fit by Adam |

# Second round, 2026-11-23

A first launch of pilots 8 and 9 was lost (VS Code restarted, probably because six SSWM
processes used too much memory). The results below are from the relaunch.

## Pilot 8: SSWM mutation size

- **Question:** which mutation size gives the best log F in a fixed time?
- **Setup:** D1, mode 3, K = 24, kappa_eff = 1.55, all 24 environments per step, 45 minutes on one
  core (two runs at a time, sharing the machine with pilot 9), 2 seeds. "Broad" draws each
  mutation's standard deviation log-uniform in 0.005-0.5. No stopping rule, no shrinking.
- **Result** (log F, seed 0 / seed 1):

  | Minutes | 0.05 | 0.2 | broad |
  | --- | --- | --- | --- |
  | 5 | -0.506 / -0.466 | -0.399 / -0.370 | -0.431 / -0.480 |
  | 10 | -0.294 / -0.273 | -0.240 / -0.201 | -0.296 / -0.335 |
  | 20 | -0.125 / -0.119 | -0.125 / -0.096 | -0.161 / -0.165 |
  | 30 | -0.075 / -0.075 | -0.082 / -0.072 | -0.109 / -0.105 |
  | 45 | **-0.045 / -0.053** | -0.060 / -0.059 | -0.070 / -0.069 |
  | minutes to fit (-0.5) | 5.3 / 4.5 | 3.3 / 3.0 | 3.8 / 4.5 |

- **Reading:** 0.2 is faster early, 0.05 ends best, broad is never best. At 0.2, some late
  steps (1,579 and 5,190) had no beneficial candidate among 256, so it is becoming too large;
  at 0.05 there were none. No run had converged.
- **Doubling rule** (a run is long enough if doubling its length changes log F by less than the
  seed spread): not met by any run. From 22.5 to 45 minutes log F still rose by 0.056 (0.05), 0.038
  (0.2) and 0.074 (broad), against a gap between the two seeds of at most 0.008. Two seeds give
  only a rough spread, and it is so small that this rule may be too strict to be useful.

## Pilot 9: plain gradient descent, is it slow or stuck?

- **Question:** with the largest learning rate obeying the drop rule (log F on all environments
  never falls more than 0.05 below its best), does a long run get past the common-shift solution?
- **Setup:** search from large to small rates (factor 2), 3,000 steps, then 60,000 steps at the first
  rate that passes. delta/tau = 2, gamma = 0.5, one seed.
- **Result:**

  | Setting | Rate | log F at 60,000 steps | -kappa_eff / 2 | Gain in last 10,000 steps | Minutes |
  | --- | --- | --- | --- | --- | --- |
  | D1, mode 3, K = 24 | 0.25 | -0.012 | -0.78 | 0.0045 | 31 |
  | full, mode 1, K = 4 | 0.125 | -0.511 | -0.81 | 0.0172 | 41 |
  | full, mode 3, K = 256 | 0.0039 | -0.791 | -0.80 | 0.0002 | 53 |

- **Reading:** D1 works. Full mode 1 is slow: it had not reached -0.5, which Adam reached in 4-49
  seconds. Full mode 3 is stuck in practice: at its final pace it would need over 10 million
  steps to fit, unless it speeds up; Adam reached -0.5 in 50-94 seconds at three of four rates
  (pilot 4). Adam's runs were not held to the drop rule.
- **Note on D1:** plain gradient descent reached -0.012 on the GPU in 31 minutes; the best SSWM run
  reached -0.045 in 45 minutes on one core. Not a like-for-like comparison.

# Run logger (2026-11-24), choices to review

| # | Choice | Why |
| --- | --- | --- |
| 14 | `scalars.csv` (log F, running minimum, progress) has every step or fixation; the slower quantities (distances from start, sign flips, weights at zero, number of fit environments) go in `structure.csv` every 10 steps or 100 fixations | The spec asks for all of them every step, which slows runs |
| 15 | For D3, log F is logged at the evaluations only; `training.csv` has the training estimate and noise levels at every step | Follows the evaluation schedule you approved |
| 16 | `env_seed` sets the environments, the run seed everything else, so repeats share environments | D1's repeats must be comparable |
| 17 | Gradient descent repeats perturb only the initially nonzero weights (1% of c); new mode 3 edges start at exactly 0 | The spec says new edges start at 0 |
| 18 | A finished run's folder is never overwritten; reruns are skipped | Protects data |
| 19 | SSWM stops after 1,000 consecutive steps without a beneficial candidate | Safeguard against an endless loop |
| 20 | The noisy evaluation goes through environments in blocks of 16 | At large K it would not fit in memory; same numbers |

# Third round, 2026-11-24

## Pilot 10: Adam learning rate under the drop rule

- **Question:** which Adam rates never let log F on all environments fall more than 0.05 below its best?
- **Setup:** rates 0.001, 0.003, 0.01, 0.03; 6,000 steps (3,000 with noise); delta/tau = 2, gamma = 0.5; one
  seed. With noise, drops are measured only at the scheduled evaluations.
- **Result without noise** (log F at the end; "first drop" = step where the drop first exceeds 0.05):

  | Setting | 0.001 | 0.003 | 0.01 | 0.03 |
  | --- | --- | --- | --- | --- |
  | mode 1, K = 4 | -0.349 | -0.324 | **-0.315** | -0.314, drop 0.24 at step 1 |
  | mode 2, K = 4 | -0.224 | -0.194 | **-0.185** | -0.174, drop 0.24 at step 1 |
  | mode 3, K = 256 | **-0.380** | -0.355, drop 5.2 at step 1 | -0.368, drop 127 at step 1 | see `pilot10.json` |

  Bold: largest rate that obeys the rule (0.01 in modes 1 and 2, 0.001 in mode 3).
- **With noise** (K = 16): in mode 2 all rates obey the rule; in mode 3 only 0.001 does (largest drop 0.0499,
  barely); 0.003 drops 0.07, 0.01 drops 0.65, and 0.03 got stuck at log F = -9.5. Run times
  180-260 s for 3,000 steps, so about 60-85 ms per step including evaluations.

## Pilot 10b: can noise help at these settings?

- **Question:** noise in one output direction u raises log F only if the mismatch along u, squared and
  averaged over environments, exceeds tau^2 (limit of small noise). Is that so after training?
- **Result** (largest such value over all directions, in units of tau^2; above 1 means noise can help):

  | Mode, K, delta/tau, gamma | start | after 1,500 Adam steps | log F then |
  | --- | --- | --- | --- |
  | 2, 4, 2, 0.5 | 2.0 | 0.18 | -0.21 |
  | 2, 16, 2, 0.5 | 1.8 | 0.10 | -0.61 |
  | 3, 16, 2, 0.5 | 1.8 | 0.007 | -0.005 |
  | 2, 16, 3, 1 | 0.7 | 0.37 | -2.20 |
  | 2, 64, 2, 0.5 | 1.7 | 0.04 | -0.78 |

- **Reading:** noise can help at the start (the shift common to all environments) but not after training, at
  or above capacity. Leftover mismatch is spread over many directions. Mean noise levels fell in the
  noisy runs of pilot 10 (0.01 to 0.0003-0.005), except the run at 0.03 in mode 3, which froze.
  Averages could hide single nodes with rising noise. So D3 as planned cannot show
  permanent noise above capacity. Pilot 13 (running) searches for settings where noise helps.

## Pilot 11: capacity of the D1 network (mode 3)

- **Question:** largest K that Adam fits (log F > -0.5)? Adam at 0.003 (0.01 as a second try), because
  plain gradient descent is slower. delta/tau = 2, gamma = 0.5 (kappa_eff = 1.54). "Fit" is the first
  time log F crosses -0.5.
- **Result:**

  | K | 32 | 48 | 64 | 80 | 88 | 96 | 104 | 112 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | steps to fit | 453 | 751 | 1,207 | 2,337 | 6,252 | 11,638 | 29,698 | not in 30,000 (best -0.515) |

  No sharp edge: the steps needed rise quickly with K, so "capacity" depends on the training time. The formula gives
  25 / (1 - 1/1.54) = 71. Proposed D1 values: K = 48, 72, 96 (awaiting Robert).

## Pilot 12: SSWM cost against K, and the random-16 arm

- **Result** (float64, 2 threads): all environments 5.4, 8.3, 12.8 ms per step at K = 24, 48, 96; random 16:
  4.1-4.8 ms at any K. 300,000 fixations take about 27, 41, 64 minutes with all environments.
- **Random 16, K = 48:** after 298,865 steps log F = -0.696, from -0.760 at 27,500 (common-shift level about
  -0.78). Largest drop below the best so far, checked every 500 steps: 0.003. Very slow; no
  all-environments run of the same length exists at this K, so the cause is not established.

## Pilot 13: are there settings where noise helps?

- **Question:** in a trained network, would a little noise in any single node raise log F? And does training with
  evolvable noise end better than without?
- **Test:** 40 settings (mode 2: K = 2, 4, 8, 16; delta/tau = 2, 4, 6, 8; gamma = 0.5, 1; plus 8 in modes 1 and 3), each
  trained noise-free by Adam for 3,000 steps; then the exact small-noise gain of every node (`fitness.noise_gains`,
  positive = helps). Ten settings (the eight largest gains and the two lowest) also trained with evolvable noise from 0.01.
  One seed; most runs had not converged.
- **Result: noise helped nowhere.** The largest gain in any node of any setting was 3.5e-6 per unit variance, which is
  zero in practice; in mode 3 every gain was negative. 28 of 40 settings were not fit; in 15 of these the mismatch exceeded
  tau in some direction, so noise *could* have helped if it pointed there. In all ten noisy runs no noise level ended above
  0.0114 (start 0.01) and most fell to about 0.001-0.004. Noisy and noise-free final log F differ by at most 0.023; switching
  the noise off changes log F by at most 0.0008.
- **Why (pilot 13b):** noise in TF i moves outputs along J_i, its effect on them. It helps only if the mismatch along J_i
  exceeds tau. In three settings above capacity the alignment, (J_i.d)^2 / (|J_i|^2 tau^2) averaged over environments
  (needs to exceed about 1), was at most 0.09 and the median 0.0001-0.005; the value for a random direction is 0.007-0.012.
  Reason: our targets vary independently for every gene, so the mismatch does not line up with any TF's set of target genes.
  An output gene's own noise had no meaningful positive gain in any setting.
- **Limits:** tests single nodes at zero noise around trained solutions, so a joint change of weights and noise could in
  principle still help; K up to 16 in mode 2; only Adam.

## Pilot 14: does noise help during training?

- **Question:** does a little noise in any node raise log F at some point in a run, below, near or above capacity?
- **Test:** noise-free Adam training (2,000 steps, one seed, delta/tau = 2, gamma = 0.5); largest gain of any node (per unit
  variance, positive = helps) at 9 steps, in mode 2 with K = 4, 8, 16, mode 3 with K = 16 and mode 1 with K = 4. Labels are
  by final log F: mode 2 fits at K = 4 and 8 and not at 16.
- **Result:** a small benefit at the very start, gone by step 100. Mode 2 and mode 1: largest gain 0.001, at most 1 node above
  0.001, falling to about 0.0002-0.0005 by step 10 and effectively 0 by step 100, the same at K = 4, 8, 16. Mode 3 (K = 16): largest
  0.016 at step 1 (6-7 nodes of each TF noise type above 0.001), 0.0006 by step 10, negative from step 300. So there is no
  sign that above capacity keeps noise useful.
- **Reading:** a gain of 0.016 is a rise in log F of 0.016 only if the noise variance were 1; at the starting level 0.01 (variance
  1e-4) it is negligible, and noise would have to grow 100-fold in under 100 steps, which Adam at these rates cannot do.
  Part of the early gain may come from noise shifting the mean (curvature), not from spreading bets; not separated.

## Pilot 15: larger targets with large, fast noise

- **Question:** does noise become useful with a low starting fitness (about -100), large starting noise and fast noise?
- **Test:** full network, K = 16, delta/tau = 19, gamma = 0.5, 2,000 Adam steps, one seed. Modes 2 (Adam 0.01) and 3 (0.001);
  noise-free, small slow noise (start 0.01, rho = 1), large fast noise (start 0.5, rho = 10). Figure:
  `results/figures/pilot15_trajectories.png`. (An initial sweep of 28 runs, mode 2 only, was stopped at Robert's request.)
- **Result** (log F noisy minus noise-free):
  - Small slow noise: no effect in either mode; levels fall from 0.01.
  - Large fast noise, mode 2: +5.2 at step 20, +2.7 at 40, 0 at 60, then -2.5 for the rest of the run.
  - Large fast noise, mode 3: about -1 until step 200, **+5 to +7 at steps 300-600**, 0 at 800, -3.8 at 1,000. That is while the
    noise-free run sits at the common-shift plateau (-39 to -37 at steps 40-200) and then escapes it. Some TF noise levels rise
    (20 of 248 transcription, 8 activity, above twice their start) over those same steps, then the mean falls.
  - Noise did not persist usefully: at the end noise-free is better in both modes (mode 2: -32.5 against -35.2; mode 3: -0.53
    against -1.57).
- **Bug found here:** levels reaching the maximum (10) stayed there because the clip had zero gradient. Fixed afterward
  (log sigma is now clipped after each step; test added). In these runs 15 transcription and 7 activity levels (mode 2) and 4
  transcription (mode 3) were stuck at 10 at the end, so the late part of the large-noise runs is not trustworthy.
- **Evaluation quality:** effective sample size in mode 3 fell to 0.4% of 256 draws (about 1 draw) at steps 240-1,200, so log F
  there is estimated from very few effective draws. The spec asks for more draws when this is below 25%; not done here.
  Mode 3 noise-free also drops by several units in single steps, so the rate 0.001 breaks the drop rule at this delta/tau.

## Pilot 15b: rerun with the bug fixed and more noise draws

- **Changes from pilot 15:** noise levels can come back from the maximum; 128 training and 4,096 evaluation draws; mode 3 at
  Adam 0.0003 for 6,000 steps (mode 2: 0.01, 2,000 steps). Same seed and targets (K = 16, delta/tau = 19, gamma = 0.5), large fast
  noise (start 0.5, rho = 10) against noise-free. Figure: `results/figures/pilot15b_trajectories.png`.
- **Mode 3 (easier to fit: noise-free reaches -0.61):** noisy minus noise-free log F is about 0 until step 500, **+6 to +8.6 at steps
  750-1,750**, -1 by 2,250 and -5 to -5.7 at 2,750-4,000; at the end -3.1 against -0.61. While the noisy run is ahead, the largest
  transcription noises rise from 0.5 to 10 (7 of 248 above 1 at step 1,190) and the average dips then rises slightly. This repeats pilot 15.
- **Mode 2 (above capacity):** +1.7 at step 50, about +0.2 to +0.56 from step 300 on, +0.3 at the end (-32.15 against -32.45).
  With the bug in pilot 15 the same comparison gave -2.5, so that difference was the bug.
- **Does the network use the noise?** Switching the noise off at the end changes log F from -3.1 to -18.7 in mode 3, so the
  trained network relies on it, at least partly by its effect on the mean (large noise shifts outputs). In mode 2 it changes nothing.
- **Limits:** one seed. In mode 3 the effective sample size was 0.04-3% of 4,096 (about 2-100 draws) over most of the
  run, so log F there is still uncertain. The noise-free mode 3 run still drops by up to 3.5 in single steps at 0.0003.
  Noise levels at 10 at the end: 4 transcription, 2 activity (mode 2), 1 transcription (mode 3).

## Pilot 16 (D1 part): noise in mode 3 at large targets

- **Test:** D1 network, mode 3, gamma = 1, delta/tau = 16 (starting log F about -64), Adam 0.001, 6,000 steps, one seed; K = 16, 24, 32;
  noise-free against large fast noise (start 0.5, rho = 10). Figure: `results/figures/pilot16_trajectories.png`. Orange curve = log F if
  each output sat at its noisy average without spread (`fitness.mean_only_log_fitness`).
- **None of the three K is fit at these targets** (noise-free log F after 6,000 steps: -1.8, -3.8, -9.5, all still improving), so the
  planned labels "below / near / above capacity" do not apply; they only order the difficulty.
- **Result** (log F, noise-free / noisy / averages without spread):

  | K | step 500 | step 1,000 | step 6,000 |
  | --- | --- | --- | --- |
  | 16 | -40.1 / -32.6 / -44.7 | -18.4 / -16.8 / -43.1 | -1.8 / -2.4 / -17.0 |
  | 24 | -48.0 / -48.1 / -48.0 | -41.3 / -37.9 / -42.3 | -3.8 / -5.9 / -18.3 |
  | 32 | -48.1 / -48.2 / -48.2 | -44.0 / -43.9 / -43.9 | -9.5 / -9.5 / -9.5 |

  K = 16 and 24: noise is ahead for a while, as in mode 3 on the full network, then behind. One or two transcription levels and up to four
  activity levels rise to about 10 (the maximum) after step 300-600 and stay high; the others decay. The noisy log F is far above the
  averages-only value (by 14.6 and 12.4 at the end), so the spread itself carries fitness: this is hedging, not a mean shift. K = 32: all
  noise decays and noise makes no difference.
- **Reading:** noise was used where the targets were easier, not where they were hardest. With noise switched off at the end log F is
  -21.0 and -21.2 (K = 16, 24), so the noisy networks depend on it.
- **Limits:** one seed, no convergence; effective sample size in the noisy runs at K = 16 and 24 was about 0.1-3% of 2,048 (about 2-60 draws).

# Quick pilots of each deliverable, 2026-11-24

## D1 quick pilot: do SSWM and gradient descent find different networks?

- **Setup:** D1 network, mode 3, delta/tau = 2, gamma = 0.5, all environments per step, sigma_m = 0.05; SSWM 100,000 fixations, gradient descent 10,000
  steps at 0.25. K = 24 (2 runs each), 48 and 96 (1 each). Compared at matched relative progress p'. Figure: `results/figures/quick_d1.png`; numbers
  `quick_d1.json`.
- **Result:** all runs trained: log F at the end, SSWM / gradient descent: -0.19 / -0.20 (K = 24), -0.43 / -0.46 (48), -0.58 / -0.61 (96); 13, 20 and
  29 minutes per SSWM run. At K = 24, p' = 0.9: TF correlation between methods 0.85 against 0.96 between two SSWM seeds, CKA 0.84 against 0.90; at the end 0.82 / 0.80
  against 0.95 / 0.94; output difference on new signals 0.97 against 0.56 tau_g, weight distance 22 against 14. No difference up to p' = 0.5.
- **Limits:** one K has a within-method baseline, two SSWM seeds. Two gradient descent repeats are almost identical (a 1% perturbation is not enough),
  so they give no spread. The comparison also mixes method with step size.

## D2 quick pilot: capacity

- **Setup:** full network, Adam (mode 1: 0.01, 3,000 steps; mode 3: 0.001, 6,000), one realization, delta/tau = 2; mode 2 from pilot 13. A run that reaches
  log F = -0.5 stops, so its value is not how far it could go. Figure: `results/figures/quick_d2.png` (hollow = stopped when fit).
- **Result** (largest K fit, next K not fit): gamma = 0.5: mode 1 between 4 and 8 (-0.519 at 8), mode 2 between 8 and 16, mode 3 between 256 and 384 (-0.502 at
  384, just short); gamma = 1: mode 1 between 2 and 4, mode 2 between 4 and 8, mode 3 between 128 and 256. Ordering mode 1 <= mode 2 << mode 3, and capacity falls with
  gamma. Formula (k + 1 = 3 regulators per output, n_eff = 211, kappa_eff about 1.6 and 3.0): about 8 and 4.5 for modes 1-2, about 570 and 320 for mode 3. Mode 3 is
  measured below the formula; unfit runs had not converged.

## D3 quick pilot: is the noise effect repeatable?

- **Setup:** pilot 16's settings (D1 network, mode 3, delta/tau = 16, gamma = 1, large fast noise) at two more seeds (targets, signals and noise draws). Figure:
  `results/figures/pilot16_seeds.png`.
- **Result** (noisy minus noise-free log F; three seeds):

  | K | largest lead | at step | at step 6,000 |
  | --- | --- | --- | --- |
  | 16 | +7.7, +8.2, +8.1 | 600, 600, 700 | -0.6, -1.9, -2.4 |
  | 24 | +3.8, +5.3, +4.1 | 1,100, 1,200, 1,400 | -2.1, -3.2, -3.1 |

  In all six runs, noise first helps and then holds the network back; one or two transcription and one or two activity levels stay above 1 at the end, the rest decay. The log F of the
  noisy averages without spread is 12-25 lower at the end than the noisy log F, so the lead is carried by spread (hedging), at least by this measure.
- **Limits:** effective sample size of the evaluation about 0.4-1% of 2,048 (a median of about 8-22 draws), so values are uncertain; the runs had not converged; D3 was
  to use the full network.

# Teacher design pilots, 2026-11-25

Pilots of a new design discussed with Robert on 2026-11-25. **Nothing here is in SPEC.md or DECISIONS.md yet**; Robert decides
after seeing these results. Code: `scripts/pilot_teacher.py`; results: `results/summaries/pilot_teacher_*.json`. One seed unless
stated. All work is uncommitted on the branch `base-network`.

## The design being piloted

- **Convention (reference-centered):** weights are the RegulonDB signs; in the reference state (all signals 0) every promoter is
  at half maximum and every sensor half active; values are log changes from that state. Switch `model.CENTERED`, off by default.
- **Teacher:** the E. coli wiring with random weight sizes (log-normal, median 0.5, log-standard deviation 0.4) and random
  biases (standard deviation 0.5). The optimum for a true signal s is the teacher's output.
- **Signals:** every true signal has variance 1; signals are in random groups of 5 with correlation c inside a group (c = 0:
  independent). The network senses s_k + alpha r_k xi_k, with r_k log-uniform in [1/3, 3] fixed per signal and xi_k redrawn at
  every draw (the same for the whole population).
- **Students:** sparse (E. coli edges) or dense (old mode 3), from small random weights (standard deviation 0.05), sensors at
  their signs. Adam, 16 fresh environments per step, step size falling to a tenth over the run (sparse 0.01, dense 0.001).
- **Fitness width:** tau^2 = 1.5, one hundredth of the summed variance of the optima (about 150), so a network that ignores
  all signals scores about -50. This is far stricter than the old tau_g = 0.3 (it corresponds to tau_g = 0.029).
- **Evaluation:** 256 fixed environments; with noise, 256 fixed noise draws each.

## Teacher scale and tolerance (stage `teacher`)

- **Question:** which teacher weight size avoids runaway values when all signals vary, and which tolerance lets hedging pay?
- **Result:** share of output values below -5 (log change from half maximum) over 2,000 environments: median weight 1.0: 2.3%
  (lowest -248); 0.85: 0.9%; 0.7: 0.3% (lowest -50); 0.6: 0.1%; **0.5: 0.02% (lowest -16), chosen**. At 0.5, the per-gene
  standard deviation of the optimum is 0.18 (median). Six signals carry much of the variation (largest squared response per
  unit signal 15, median 0.17).
- **Tolerance:** hedging along a signal's direction pays only if (squared response length) x (variance the sensed signals leave
  unexplained) exceeds tau^2. Number of the 123 signals above that at alpha = 1: 3 at tau^2 = S^2/30, **14 at S^2/100 (chosen)**,
  26 at S^2/300.

## D2 pilot: does a dense wiring cope better with unreliable signals?

- **Hypothesis:** no gap between wirings when signals are independent; the dense network pulls ahead when signals are correlated,
  because it can pool correlated cues.
- **Setup:** no noise inside the network, 3,000 steps, final log F on the evaluation set. References on 1,024 fresh environments:
  "ignore" = a constant output at the mean optimum; "trusting" = the teacher fed the sensed signals; "best estimate" = the
  teacher fed the best linear estimate of each true signal from its group's sensed signals.

  | c | alpha | sparse | dense | dense - sparse | ignore | teacher, trusting | teacher, best estimate |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 0 | 0 | -0.30 | -0.46 | -0.15 | -50.1 | 0 | 0 |
  | 0 | 0.5 | -17.53 | -17.72 | -0.19 | -50.1 | -37.6 | -17.9 |
  | 0 | 1 | -30.92 | -31.36 | -0.44 | -50.1 | -190.5 | -34.6 |
  | 0 | 2 | -40.80 | -41.52 | -0.72 | -50.1 | -1165.7 | -48.8 |
  | 0.7 | 0 | -0.29 | -0.50 | -0.21 | -52.5 | 0 | 0 |
  | 0.7 | 0.5 | -17.61 | -13.20 | **+4.41** | -52.5 | -38.3 | -12.7 |
  | 0.7 | 1 | -30.83 | -23.14 | **+7.69** | -52.5 | -192.9 | -24.1 |
  | 0.7 | 2 | -40.90 | -34.63 | **+6.27** | -52.5 | -1170.8 | -39.6 |

- **Reading:** as predicted. With independent signals the dense network is never ahead (it is 0.2-0.7 behind, probably slower
  training). With correlated signals it is ahead by 4-8 once signals are noisy, and the sparse network scores the same as with
  independent signals, so it gains nothing from the correlation. The gap is not monotonic in alpha (smaller at 2 than at 1): at
  very high noise every network approaches the "ignore" level.
- **Check that training works:** every network damps its response to noisier signals. Rank correlation between a signal's noise
  level and the student's response to it (relative to the teacher's): -0.91 to -0.98 in all 12 noisy runs; at alpha = 1 the
  response ratio is about 0.75 for the quietest third of signals and 0.17 for the noisiest third.
- **Limits:** one seed (one teacher, one grouping, one set of noise levels); runs not checked for convergence.

## D3 pilot: evolvable noise (first round, superseded by the follow-up below)

- **Setup:** as D2 with every node's noise level evolvable (start 0.1, 16 noise draws per environment per step), 2,000 steps;
  compared with noise-free runs of 2,000 steps.

  | wiring | c | alpha | with noise | noise-free | gain | sensors with noise above 0.3 (of 130) |
  | --- | --- | --- | --- | --- | --- | --- |
  | sparse | 0 | 0 | -0.28 | -0.39 | +0.10 | 0 |
  | dense | 0 | 0 | -0.98 | -0.74 | -0.24 | 0 |
  | sparse | 0 | 1 | -20.31 | -31.14 | **+10.82** | 7 |
  | dense | 0 | 1 | -21.13 | -31.35 | **+10.22** | 3 |
  | sparse | 0.7 | 0 | -0.43 | -0.37 | -0.06 | 0 |
  | dense | 0.7 | 0 | -1.20 | -0.98 | -0.22 | 0 |
  | sparse | 0.7 | 1 | -20.41 | -31.35 | **+10.94** | 7 |
  | dense | 0.7 | 1 | -16.07 | -23.21 | **+7.15** | 1 |

- **Reading:** with reliable signals no noise evolves and nothing is gained; with unreliable signals a few sensor noise levels
  rise to 1-2.5 and log F is 7-11 higher. The noisy sensors are those of hub regulators (H-NS, Lrp, FNR, CRP, sigma54, sigma38);
  no output gene's noise exceeds 0.3. Rank correlation between a sensor's noise and the unpredictable variance of its signals:
  +0.43 to +0.51. With correlated signals the dense network gains less from noise (+7.2 against +10.9) and has fewer noisy
  sensors (1 against 7), as hypothesis 2 predicts.
- **Why this round is inconclusive:** (1) the dense runs used a noise step size 10 times smaller than the sparse runs (it was tied
  to the weight step size), so their noise levels had moved less: most dense sensors were still at their starting value 0.1, and
  the dense network also showed fewer noisy sensors with independent signals (3 against 7), where no difference is predicted.
  (2) The effective sample size of the evaluation is 0.4% of 256 draws, about 1 draw, in every run with unreliable signals, so the
  noisy log F values are rough. Too few draws bias this estimate low, not high (it is the log of an average), but the size of the
  gain is uncertain. Both are addressed in the follow-up.

## D1 pilot: SSWM against gradient descent (first round, superseded by the follow-up below)

- **Setup:** small network, dense wiring, 24 fixed training environments, no noise, tau^2 from the same rule (tau = 0.47); SSWM
  60,000 fixations (sigma_m = 0.05), plain gradient descent 20,000 steps; two starting points each.
- **Result:** training log F: SSWM -0.48, -0.53; gradient descent -0.17, -0.17 (start -142). Held-out log F: -18.2, -13.0 and
  -13.6, -10.3, so no network generalizes at K = 24. Weight correlation: 0.86 between the gradient descent runs, 0.68 between the
  SSWM runs, 0.68-0.83 between methods. 25-29% of each student's weight is on the teacher's real edges (8% of all edges).
- **Inconclusive:** the methods were stopped at different training fitness, and there are two runs per method.

## D1 follow-up: at equal training fitness, with repeats

- **Question:** do SSWM and gradient descent end at different networks, beyond the differences between repeats of one method?
- **Setup:** small network (18 TFs, 6 sigma factors, 500 outputs), dense wiring, no noise, teacher-defined optima, K = 24 and
  K = 96 fixed training environments, 256 held-out. Every run stops when training log F passes -0.3 (checked every 2,000
  fixations or 1,000 steps), so all are compared at equal progress. Three starting points (small random weights) per method
  and K. At K = 24 also two more runs per method from starting point 0 with other random mutations (SSWM) or mini-batches
  (gradient descent). SSWM: sigma_m = 0.05, 256 candidates, all environments per step. Gradient descent: plain, 16 environments
  per step, step size 0.005 tau^2.
- **Cost:** SSWM needed 80,000-104,000 fixations at K = 24 (11-14 min) and 144,000-216,000 at K = 96 (about 40-60 min, while
  sharing the machine); gradient descent 11,000-13,000 steps at K = 24 and 25,000-99,000 at K = 96 (one run stopped at -0.36).
- **Result, K = 24** (weight correlation over all dense weights; held-out output difference in units of tau_g):

  | Pair of runs | n | weight correlation | held-out output difference |
  | --- | --- | --- | --- |
  | gradient descent, same start, other mini-batches | 3 | 1.000 | 0.16 |
  | gradient descent, different starts | 3 | 0.83 (0.81-0.85) | 3.2 |
  | SSWM, same start, other mutations | 3 | 0.58 (0.50-0.70) | 3.6 |
  | SSWM, different starts | 3 | 0.63 (0.60-0.66) | 4.6 |
  | SSWM against gradient descent, same start | 11 | 0.74 (0.70-0.82) | 3.2 |
  | SSWM against gradient descent, different starts | 6 | 0.69 (0.64-0.74) | 4.3 |

- **Result, K = 96:** held-out log F is -0.55 to -0.86 in all six runs (at K = 24 it is -10.7 to -17.4), and held-out outputs
  differ by about 1 tau_g for every kind of pair. Weight correlations stay as at K = 24: 0.86 between gradient descent runs,
  0.58 between SSWM runs, 0.73 between methods from the same start.
- **Other differences:** SSWM networks carry more total weight (sum of |W| 890-1,050 against 630-640 at K = 24; 710-850 against
  480-500 at K = 96) and are less like the teacher (weight correlation with the teacher 0.50-0.61 against 0.62-0.63 at K = 24;
  0.51-0.74 against 0.75-0.77 at K = 96). Held-out log F at K = 24: SSWM -10.7 to -17.4, gradient descent -12.1 to -17.3.
- **Reading:** gradient descent's endpoint is fixed by its starting point; mini-batch sampling changes almost nothing. SSWM's
  endpoint is mostly chance: two SSWM runs from one start differ as much as runs from different starts. An SSWM run is closer
  to the gradient descent run from its start (0.74) than to another SSWM run (0.58), so SSWM behaves like the gradient descent
  solution plus a large random spread, not like a systematically different solution. With enough environments (K = 96) all
  runs agree in function on new signals while their weights still differ: the same function from different networks.
- **Against the hypothesis** ("between-method differences exceed within-method differences"): true measured against
  gradient descent's spread, false measured against SSWM's own spread.
- **Limits:** one teacher and one environment set; three runs per cell; runs stop at -0.3, not at convergence, and weights may
  keep moving; one mutation size.

### D2/D3 follow-up: longer runs, equal noise step size, a second seed (2026-11-25, late)

- **Why:** in the first round the dense runs' noise levels moved 10 times more slowly than the sparse runs' (their step size
  was tied to the weight step size), and noise-free baselines had a different number of steps. Here every run has 4,000 steps,
  the noise step size is 0.03 for both wirings (`--noise_lr 0.03`), and each noisy run has a noise-free run in the same file.
- **Runs:** `scripts/pilot_teacher.py d23 --steps 4000 --noise_lr 0.03`; seed 100 (tag `c`): c = 0, 0.7 and alpha = 0, 0.5, 1;
  seed 200 (tag `d`): c = 0, 0.7 and alpha = 1. A seed sets the teacher, the signal groups, the per-signal noise levels and the
  student's start. Results: `results/summaries/pilot_teacher_d23_{c,d}.json`.
- **All values:** log F averaged over 256 fresh evaluation environments (0 = perfect, about -50 = ignoring the signals).

  D2 (students without noise):

  | seed | c | alpha | sparse | dense | dense - sparse |
  | --- | --- | --- | --- | --- | --- |
  | 100 | 0 | 0 | -0.24 | -0.36 | -0.12 |
  | 100 | 0 | 0.5 | -17.51 | -17.62 | -0.11 |
  | 100 | 0 | 1 | -30.84 | -31.24 | -0.41 |
  | 200 | 0 | 1 | -23.24 | -23.76 | -0.52 |
  | 100 | 0.7 | 0 | -0.26 | -0.34 | -0.08 |
  | 100 | 0.7 | 0.5 | -17.73 | -12.95 | +4.78 |
  | 100 | 0.7 | 1 | -31.15 | -22.71 | +8.44 |
  | 200 | 0.7 | 1 | -24.62 | -17.67 | +6.96 |

  D3 (same settings with evolvable noise). Gain = log F with evolvable noise minus log F of the noise-free run. Noisy sensors =
  regulators, of the 130 with a sensor, whose evolved sensor noise exceeds 0.3. rho = Spearman rank correlation, over those 130,
  between evolved sensor noise and the unpredictable variance of the signals the regulator senses.

  | seed | c | alpha | gain, sparse | gain, dense | noisy sensors, sparse / dense | rho, sparse / dense |
  | --- | --- | --- | --- | --- | --- | --- |
  | 100 | 0 | 0 | -0.08 | +0.03 | 0 / 0 | - |
  | 100 | 0.7 | 0 | +0.04 | +0.01 | 0 / 0 | - |
  | 100 | 0 | 0.5 | +4.92 | +5.21 | 6 / 7 | +0.33 / +0.52 |
  | 100 | 0.7 | 0.5 | +5.10 | +3.46 | 7 / 5 | +0.40 / +0.55 |
  | 100 | 0 | 1 | +10.88 | +11.35 | 8 / 6 | +0.47 / +0.68 |
  | 200 | 0 | 1 | +6.28 | +6.56 | 8 / 6 | +0.35 / +0.70 |
  | 100 | 0.7 | 1 | +11.26 | +7.98 | 6 / 7 | +0.48 / +0.61 |
  | 200 | 0.7 | 1 | +7.99 | +5.06 | 9 / 8 | +0.31 / +0.64 |

- **D2 reading:** the dense wiring is ahead only when the signals are both noisy and correlated (+4.8 to +8.4); everywhere else
  it is 0.1 to 0.5 behind. Same in both seeds.
- **D3 reading, H1:** no noise evolves when sensing is exact; with noisy sensing a few hub regulators (H-NS, Lrp, FNR, CRP,
  sigma54, GlrR) evolve large sensor noise and the gain grows with alpha. The rank correlation with unpredictable variance is
  positive in every run but moderate, because the noise sits in a handful of regulators and is not graded across all of them.
- **D3 reading, H2** (at c = 0.7 the sparse wiring evolves more noise than the dense one): not supported as a statement about
  noise levels (similar numbers of noisy sensors). What does hold in all three c = 0.7 comparisons: the dense wiring gains less
  from noise (by 1.6 to 3.3), while at c = 0 the two gain the same. This restatement was made after seeing the data.
- **Limits:** with evolved noise the population's mean fitness is carried by its luckiest members: the effective sample size is
  about 1 of 2,048 noise draws, so the reported values are estimates biased low (2,048 draws give 0.1 to 0.7 more than 256), and
  training used 16 draws per environment. Some evolved sensor noise is 2 to 6 in units where a signal has standard deviation 1,
  which makes that sensor close to a random on/off switch. Sizes of gains and noise levels are therefore not yet trustworthy;
  directions are. Two seeds at most.

### D3 check: 64 noise draws per training step instead of 16 (2026-11-26)

- **Question:** the fitness with noise is estimated from 16 noise draws per environment in training, and is carried by the
  luckiest draws. Do the evolved noise and the gains change with a better estimate?
- **Run:** seed 100, c = 0.7, alpha = 1, both wirings, evolvable noise, `--S 64` (tag `s64`); compared with the 16-draw runs
  of tag `c`. Evaluation is the same for both (256 draws; 2,048 for the last column).

  | wiring | draws in training | log F | gain over noise-free | gain, 2,048 evaluation draws | sensors with noise above 0.3 |
  | --- | --- | --- | --- | --- | --- |
  | sparse | 16 | -19.89 | +11.26 | +11.66 | 6 |
  | sparse | 64 | -19.07 | +12.09 | +12.93 | 9 |
  | dense | 16 | -14.73 | +7.98 | +8.15 | 7 |
  | dense | 64 | -14.10 | +8.61 | +8.84 | 13 |

- **Result:** with 64 draws the gains are 0.6 to 0.8 larger and more sensors become noisy, but the picture is the same: the
  same hub regulators lead (H-NS, sigma54, Lrp, FNR, CRP; CpxR and Fur join), sensor noise levels of the two runs are rank
  correlated at 0.77 (sparse) and 0.88 (dense), the correlation with unpredictable variance is unchanged (0.47, 0.65), and the
  dense wiring still gains about 3.4 less than the sparse one.
- **Decision:** 16 draws are enough for directions and comparisons; sizes of gains are underestimated by about 1 and counts of
  noisy sensors by a third to a half. The overnight grid continues with 16 draws (64 draws cost 2.8 times the time).
- **H2 again:** with 64 draws the dense wiring has more noisy sensors than the sparse one (13 against 9), so "sparse evolves
  more noise" stays unsupported; "dense gains less from noise when signals are correlated" holds here too.

### D1 overnight: more repeats, more starts, a second teacher (2026-11-26)

- **Runs:** `scripts/pilot_teacher.py d1 --target -0.3`, small network, noise-free. Teacher seed 100 (tags `x_*`): K = 24
  with 3 starts and 2 extra repeats of start 0 per method (as before); K = 96 with 5 starts, 2 extra repeats of start 0 and
  1 of start 1 per method. Teacher seed 200 (tags `y_*`): K = 24 and K = 96, each with 3 starts and 2 extra repeats of start 0
  per method. A repeat keeps the start and the environments and changes only the mutations (SSWM) or the mini-batches
  (gradient descent). 46 runs in all. Pair values: `results/summaries/pilot_teacher_d1_pairs.json`.
- **Weight correlation between two final networks** (mean over pairs; number of pairs in brackets):

  | pair | seed 100, K = 24 | seed 100, K = 96 | seed 200, K = 24 | seed 200, K = 96 |
  | --- | --- | --- | --- | --- |
  | gradient descent, same start | 1.00 (3) | 1.00 (4) | 1.00 (3) | 1.00 (3) |
  | gradient descent, different starts | 0.84 (7) | 0.85 (24) | 0.84 (7) | 0.86 (7) |
  | SSWM, same start | 0.58 (3) | 0.61 (4) | 0.57 (3) | 0.59 (3) |
  | SSWM, different starts | 0.60 (7) | 0.56 (24) | 0.48 (7) | 0.44 (7) |
  | between methods, same start | 0.74 (11) | 0.69 (16) | 0.68 (11) | 0.73 (11) |
  | between methods, different starts | 0.68 (14) | 0.66 (48) | 0.60 (14) | 0.60 (14) |

- **Difference of outputs on 256 new signals**, root mean square per gene in units of tau_g:

  | pair | seed 100, K = 24 | seed 100, K = 96 | seed 200, K = 24 | seed 200, K = 96 |
  | --- | --- | --- | --- | --- |
  | gradient descent, same start | 0.16 | 0.18 | 0.15 | 0.20 |
  | gradient descent, different starts | 3.04 | 0.96 | 2.18 | 0.81 |
  | SSWM, same start | 3.64 | 1.12 | 4.53 | 0.89 |
  | SSWM, different starts | 4.29 | 1.08 | 5.01 | 1.23 |
  | between methods, same start | 3.23 | 1.18 | 3.75 | 0.89 |
  | between methods, different starts | 4.10 | 1.13 | 4.15 | 1.12 |

- **Per method** (means): held-out log F at K = 24: gradient descent -14.7 (seed 100), -6.2 (seed 200); SSWM -13.3, -12.1.
  At K = 96: gradient descent -0.75, -0.65; SSWM -0.67, -0.68. Sum of |W|: gradient descent 494 to 635, SSWM 803 to 995.
  Weight correlation with the teacher: gradient descent 0.63 (K = 24), 0.72 to 0.75 (K = 96); SSWM 0.49 to 0.58.
- **Result:** the first-round reading holds on both teachers and with more pairs. Ordering of weight similarity:
  gradient descent same start (1.00) > gradient descent different starts (0.85) > between methods same start (0.7) >
  between methods different starts (0.6 to 0.7) >= SSWM pairs (0.45 to 0.6). An SSWM run resembles the gradient descent run
  from its start more than it resembles another SSWM run from that start. SSWM carries about 1.6 times the total weight.
  With 96 environments every pair agrees in function to about 1 tau_g while weights differ as much as with 24.
- **Limits:** one SSWM run (seed 200, K = 96) reached the 400,000-step cap at training log F -0.51, not -0.3; runs stop at a
  set training fitness, not at convergence; one mutation size; small network only.

### D2/D3 overnight grid: 5 seeds (2026-11-26)

- **Runs:** `scripts/pilot_teacher.py d23 --steps 4000 --noise_lr 0.03`, seeds 100, 200, 300, 400, 500 (tags `c`, `d`, `e`, `f`,
  `g`). For each seed: c = 0 and 0.7 with alpha = 0, 0.5, 1, 2, both wirings, with and without evolvable noise; and c = 0.35 and
  0.9 at alpha = 1 without noise. 180 runs, none failed. Tolerance arm: tau^2 = 0.5, 4.5, 15 (default 1.5), sparse, c = 0,
  alpha = 1, seeds 100 and 200 (tags `t<seed>_<tau2>`). Tables: `scripts/pilot_grid_summary.py`; figures:
  `scripts/make_pilot_figures.py` -> `results/figures/pilot_d2.png`, `pilot_d3.png`.
- **All values:** log F on 256 fresh evaluation environments; mean ± standard deviation over the 5 seeds. A seed sets the
  teacher, the groups, the per-signal noise levels and the student's start, so the spread over seeds is mostly a spread of
  problems, and comparisons are made within a seed.

  D2 (students without noise):

  | c | alpha | sparse | dense | dense - sparse | range over seeds |
  | --- | --- | --- | --- | --- | --- |
  | 0 | 0 | -0.30 ± 0.21 | -0.39 ± 0.07 | -0.10 ± 0.14 | -0.25 to +0.10 |
  | 0 | 0.5 | -16.02 ± 2.90 | -16.31 ± 2.87 | -0.28 ± 0.10 | -0.34 to -0.11 |
  | 0 | 1 | -29.01 ± 4.51 | -29.54 ± 4.59 | -0.53 ± 0.14 | -0.67 to -0.37 |
  | 0 | 2 | -39.96 ± 5.48 | -40.78 ± 5.47 | -0.82 ± 0.18 | -1.09 to -0.65 |
  | 0.35 | 1 | -29.66 ± 5.06 | -27.92 ± 4.60 | +1.74 ± 0.73 | +0.56 to +2.54 |
  | 0.7 | 0 | -0.31 ± 0.18 | -0.38 ± 0.08 | -0.07 ± 0.11 | -0.19 to +0.11 |
  | 0.7 | 0.5 | -15.93 ± 2.96 | -12.11 ± 2.20 | +3.82 ± 0.84 | +2.70 to +4.78 |
  | 0.7 | 1 | -29.69 ± 5.56 | -21.96 ± 3.96 | +7.73 ± 1.75 | +5.20 to +9.85 |
  | 0.7 | 2 | -42.07 ± 8.82 | -34.47 ± 6.65 | +7.59 ± 2.54 | +4.17 to +11.23 |
  | 0.9 | 1 | -29.15 ± 5.68 | -15.96 ± 2.92 | +13.20 ± 2.88 | +9.29 to +16.74 |

  D3 (gain = log F with evolvable noise minus log F of the noise-free run of the same seed):

  | c | alpha | gain, sparse | gain, dense | sparse gain - dense gain | sensors with noise above 0.3, sparse / dense (mean of 130) |
  | --- | --- | --- | --- | --- | --- |
  | 0 | 0 | -0.01 ± 0.05 | +0.02 ± 0.03 | -0.03 ± 0.06 | 0 / 0 |
  | 0 | 0.5 | +5.05 ± 2.21 | +5.31 ± 2.23 | -0.27 ± 0.13 | 4.6 / 4.6 |
  | 0 | 1 | +10.64 ± 3.24 | +11.08 ± 3.32 | -0.44 ± 0.37 | 6.4 / 5.0 |
  | 0 | 2 | +14.96 ± 3.75 | +15.45 ± 3.78 | -0.49 ± 0.26 | 6.8 / 18.4 |
  | 0.7 | 0 | +0.08 ± 0.05 | +0.01 ± 0.01 | +0.07 ± 0.05 | 0 / 0.2 |
  | 0.7 | 0.5 | +5.07 ± 1.89 | +3.56 ± 1.35 | +1.51 ± 0.56 | 5.0 / 4.2 |
  | 0.7 | 1 | +11.37 ± 3.84 | +8.10 ± 2.73 | +3.26 ± 1.24 | 6.4 / 5.8 |
  | 0.7 | 2 | +16.75 ± 6.45 | +13.98 ± 5.13 | +2.77 ± 1.71 | 6.2 / 21.4 |

- **D2 result:** the dense wiring is ahead only when the signals are noisy and correlated, in every seed, and the advantage
  grows with the correlation (at alpha = 1: -0.5, +1.7, +7.7, +13.2 for c = 0, 0.35, 0.7, 0.9). Without correlation or without
  sensing noise the dense wiring is slightly behind (0.1 to 0.8).
- **D3 result:** no noise evolves when sensing is exact (10 of 10 runs per wiring have gain within 0.15 of zero); the gain
  grows with alpha; with correlated signals the dense wiring gains less than the sparse one in every seed. Sensors that
  turn noisy at alpha = 1 (number of the 20 runs in which their noise exceeds 0.3): CRP 20, FNR 15, Lrp 14, sigma54 14,
  H-NS 11, Fur 9, sigma38 8. Networks evolved with noise lose 0.2 to 3.3 when their noise is switched off, compared with the
  noise-free runs: they depend on it mildly.
- **Limits:** 16 noise draws in training (gains about 1 too low, see the 64-draw check); 4,000 steps; alpha = 0 runs end at
  -0.2 to -0.6, not 0, so they are not fully converged; one teacher scale, one group size (5), one tolerance outside the
  tolerance arm.

### Predictions from the teacher alone: references for D2, bet-hedging for D3 (2026-11-26)

- **Idea:** nothing below uses a trained student. Feed the teacher an estimate of the true signals built from the sensed
  ones and measure the mismatch to the optimum on 2,048 environments. Two estimates: *single-signal* (each sensed signal
  scaled by 1/(1 + sigma_k^2), the best use of one signal alone) and *pooled* (posterior mean given all sensed signals of
  the group; equal to the first when c = 0). The mismatch covariance has eigenvalues lambda_i (variance of the unavoidable
  mismatch along direction i of output space). Bet-hedging theory for Gaussian mismatch and freely shaped Gaussian phenotype
  noise: noise pays only along directions with lambda_i > tau^2, the best noise variance there is lambda_i - tau^2, and
  the gain in log F is the sum over those directions of lambda_i / (2 tau^2) - 1/2 - (1/2) ln(lambda_i / tau^2).
  Script: `scripts/pilot_theory.py` -> `results/summaries/pilot_teacher_theory.json`.
- **D2:** mean over seeds of the references and the simulations (log F):

  | c | alpha | single-signal reference | sparse student | pooled reference | dense student |
  | --- | --- | --- | --- | --- | --- |
  | 0 | 0.5 | -16.22 | -16.02 | -16.22 | -16.31 |
  | 0 | 1 | -31.65 | -29.01 | -31.65 | -29.54 |
  | 0 | 2 | -46.24 | -39.96 | -46.24 | -40.78 |
  | 0.7 | 0.5 | -17.01 | -15.93 | -11.26 | -12.11 |
  | 0.7 | 1 | -33.56 | -29.69 | -21.31 | -21.96 |
  | 0.7 | 2 | -49.48 | -42.07 | -36.08 | -34.47 |

  Over the 40 (seed, c, alpha) settings the sparse student correlates with the single-signal reference at 0.98 and the dense
  student with the pooled reference at 0.99. Students are usually somewhat better than their reference (sparse by 3.7 on
  average, up to 12 at alpha = 2; dense by 0.9): feeding the teacher a point estimate is not the best possible response in a
  network with saturating nodes, so the references are benchmarks, not bounds. The predicted dense advantage at alpha = 1
  (0, 3.6, 12.3, 19.9 for c = 0, 0.35, 0.7, 0.9) therefore exceeds the simulated one (-0.5, 1.7, 7.7, 13.2).
- **D3 gain:** predicted (single-signal mismatch for the sparse wiring, pooled mismatch for the dense one) against simulated,
  means over 5 seeds:

  | c | alpha | sparse: predicted | sparse: simulated | dense: predicted | dense: simulated |
  | --- | --- | --- | --- | --- | --- |
  | 0 | 0.5 | 4.22 | 5.05 | 4.22 | 5.31 |
  | 0 | 1 | 11.16 | 10.64 | 11.16 | 11.08 |
  | 0 | 2 | 18.06 | 14.96 | 18.06 | 15.45 |
  | 0.7 | 0.5 | 4.79 | 5.07 | 2.25 | 3.56 |
  | 0.7 | 1 | 12.84 | 11.37 | 6.50 | 8.10 |
  | 0.7 | 2 | 21.34 | 16.75 | 14.08 | 13.98 |

  Run by run (30 runs per wiring) predicted and simulated gains correlate at 0.97; root-mean-square difference 2.7 (sparse)
  and 1.7 (dense). The spread between seeds is predicted (seed 200: 6.4 predicted, 6.3 simulated; seed 400: 15.3, 15.3 at
  c = 0, alpha = 1). The smaller gain of the dense wiring under correlated signals is predicted: pooling leaves less
  unpredictable variance to hedge against.
- **D3 tolerance arm** (sparse, c = 0, alpha = 1; gain predicted / simulated):

  | tau^2 | seed 100 | seed 200 | directions with lambda > tau^2 (seed 100 / 200) |
  | --- | --- | --- | --- |
  | 0.5 | 56.2 / 41.3 | 35.1 / 27.0 | 22 / 22 |
  | 1.5 | 12.3 / 10.9 | 6.4 / 6.3 | 11 / 11 |
  | 4.5 | 1.73 / 1.84 | 0.55 / 0.74 | 5 / 4 |
  | 15 | 0.03 / 0.02 | 0.00 / -0.01 | 1 / 0 |

  The gain disappears when the tolerance exceeds the largest mismatch variance, as predicted.
- **Which sensors turn noisy:** predicted = regulators whose signals carry unpredictable output variance above tau^2
  (teacher's squared output change per unit signal times the signal's unpredictable variance, summed over the regulator's
  signals). Sparse wiring, 30 runs: 94% of the sensors that turned noisy (noise above 0.3) were predicted, but only 47% of
  the predicted ones turned noisy; rank correlation of evolved sensor noise with the predictor 0.50 on average (0.35 with
  the unweighted unpredictable variance used before). Dense wiring: 48% and 40%, rank correlation 0.12 (0.6 with the
  unweighted variance); at alpha = 2 about 20 sensors turn noisy against 6 to 7 in the sparse wiring. At tau^2 = 15, where no
  gain is predicted or found, 1 to 3 sensors still carry noise above 0.3: noise also sits where it is nearly neutral.
- **Reading:** the size of the benefit of noise is explained by bet-hedging with no fitted parameter; the location of the
  noise is constrained (hub regulators whose signals move many genes) but not determined, and in the dense wiring it is not
  explained by this predictor.
- **Where the prediction is off:** at alpha = 2 and at tau^2 = 0.5 the simulated gain is 20 to 30% below the prediction. Possible
  reasons, not separated here: noise can only enter through sensors and promoters and so cannot take every shape; 16 noise
  draws; saturating nodes make the mismatch non-Gaussian; the students' own mismatch differs from the reference.

### Mechanism checks on saved students (2026-11-26)

- **Runs:** the core condition again (alpha = 1; c = 0 and 0.7; both wirings; no noise) for the 5 seeds, now saving the trained
  weights (`runs/pilot_teacher/m<seed>/`, not committed) and each student's response to every signal (tags `m<seed>`).
  Sparse runs reproduce the main grid exactly, dense runs to within 0.4. Script: `scripts/pilot_mechanism.py` ->
  `results/summaries/pilot_teacher_mechanism.json`.
- **Pooling (D2).** Each student's response to one unit of sensed signal j is written as a combination of the teacher's
  responses to the signals, with coefficients B[k, j]. A student that feeds the teacher the estimate s_hat = A s_sensed has
  B = A. Means over signals (own) or over pairs of signals (others), then over the 5 seeds:

  | c | wiring | own signal: student | best single-signal use | best pooled use | other signal of the group: student | best pooled use | signals of other groups: student |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 0 | sparse | 0.50 | 0.48 | 0.48 | 0.000 | 0 | 0.0002 |
  | 0 | dense | 0.46 | 0.48 | 0.48 | 0.000 | 0 | 0.0003 |
  | 0.7 | sparse | 0.50 | 0.48 | 0.36 | 0.006 | 0.112 | 0.0003 |
  | 0.7 | dense | 0.35 | 0.48 | 0.36 | 0.112 | 0.112 | 0.0006 |

  The dense student under correlated signals uses the other signals of a group as the pooled estimate does (pair by pair
  correlation with the pooled estimate 0.74 to 0.86 in the 5 seeds) and lowers the use of the own signal accordingly. The
  sparse student does not pool (0.006) and uses each signal as if alone. Signal by signal, the own-signal use follows the
  noise level of the signal (correlation with the best use 0.8 to 0.97).
- **Bet-hedging from the student's own mismatch (D3).** Eigenvalues of the covariance of (noise-free student - optimum) on
  2,048 fresh environments give the predicted gain; compared with the simulated gain of the main grid over the 20 settings:
  correlation 0.95, root-mean-square difference 1.1. Number of directions with variance above tau^2: 7 to 13; the largest
  variance is 9 to 31 against tau^2 = 1.5.
- **Evaluation noise:** log F recomputed on 2,048 fresh environments differs from the value on the 256 evaluation
  environments by up to 2.9 (typically below 1). Single values carry that uncertainty; differences within a seed (dense
  minus sparse, noisy minus noise-free) use the same 256 environments and do not.
- **Direction of the evolved noise (D3).** Eight students with evolvable noise and saved weights (seeds 100 and 200, c = 0 and
  0.7, both wirings, alpha = 1). For each, the mismatch with its noise switched off gives the directions of output space and
  their variances lambda_i; 256 noisy individuals in each of 32 environments give the variance of the evolved noise along
  each direction. Of all the noise variance in the 1,833 output genes, 93 to 98% lies inside the 9 to 12 directions with
  lambda_i > tau^2. Along the largest direction the evolved variance is close to the predicted lambda_1 - tau^2 in the sparse
  wiring (18.7 against 18.7; 21.9 against 22.1; 11.6 against 10.2; 10.8 against 10.2) and above it in the dense wiring for
  seed 100 (31.9 against 18.9; 26.9 against 16.4; seed 200: 13.5 against 10.3; 8.3 against 7.1). Along the second and third
  directions it is 40 to 90% of the prediction, along the weaker ones 15 to 70%.
- **Reading:** the evolved noise is not spread over the genes; it is concentrated in the few directions of output space
  where the optimum is least predictable, with about the predicted size in the leading one. The shortfall in the weaker
  directions fits the simulated gains being somewhat below the predicted ones.

### Summary of the teacher-design pilots (2026-11-26)

- **D1** (SSWM against gradient descent, noise-free, small network; 46 runs, 2 teachers): gradient descent's final network
  is fixed by its start (weight correlation 1.00 between repeats, 0.85 between starts); SSWM's is mostly chance (0.6 between
  repeats, 0.45 to 0.6 between starts); an SSWM run is closer to the gradient descent run from its start (0.7) than to
  another SSWM run. With 96 environments all runs agree in function on new signals (about 1 tau_g) while weights differ.
  The hypothesis "methods differ more between than within" holds against gradient descent's spread, not against SSWM's.
- **D2** (sparse against dense under noisy sensing; 100 runs, 5 seeds): the dense wiring is ahead only when signals are
  noisy and correlated, in every seed, and the advantage grows with the correlation. Mechanism shown directly: the dense
  student pools the signals of a group as the best estimate does; the sparse student cannot.
- **D3** (the same with evolvable noise; 80 runs, 5 seeds, plus tolerance arm): noise evolves only when sensing is noisy;
  its benefit matches bet-hedging theory computed from the teacher alone (correlation 0.97, no fitted parameter), including
  its disappearance at loose tolerance and its smaller size in the dense wiring under correlated signals; the noise sits in
  hub regulators (CRP, FNR, Lrp, sigma54, H-NS) and, in output space, in the few directions where the optimum is least
  predictable. The original second hypothesis (the sparse wiring evolves more noise) is not supported as a statement
  about noise levels; "the sparse wiring gains more from noise when signals are correlated" is supported and predicted.
- **Not done:** SPEC.md and DECISIONS.md do not yet describe this design; nothing is committed; old-spec material is untouched.
- **Where the files are:** the raw D1 runs (one JSON per tag with full weight matrices, 137 MB in all) were moved from
  `results/summaries/` to `runs/pilot_teacher/d1/`, which is not committed; `scripts/pilot_teacher.py d1` now writes there.
  The pair values derived from them stay in `results/summaries/pilot_teacher_d1_pairs.json`.
