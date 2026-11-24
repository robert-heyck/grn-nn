# Pilot log

Results of the pilot runs of 2026-11-23, for Robert to review. Nothing here is a decision:
DECISIONS.md and SPEC.md are unchanged by it. Every pilot used one random seed.

## To do later

- **REMIND ROBERT, when the results of pilots 10-12 are pushed and the repo is about to be shared: create the shared OneDrive folder first.**
- Robert: say when collaborators have joined, so pull requests resume (CLAUDE.md, Git).
- Redraw the network figure so it reads as a sparse neural network.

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
