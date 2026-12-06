# Pilot log

Running record of the runs and what they showed, in order. This file covers the teacher design (`docs/SPEC.md`), from
its first pilots on 2026-11-25 to the runs behind the presentation figures (`results/figures/pres_*.png`). The pilots
of the earlier design are in `docs/PILOT_LOG_v1.md`. Later entries correct earlier ones where stated.

# Teacher design pilots, 2026-11-25

Pilots of the design discussed with Robert on 2026-11-25, which became the specification (`docs/SPEC.md`) on 2026-11-30.
Code: `scripts/pilot_teacher.py`; results: `results/summaries/pilot_teacher_*.json`. One seed unless stated.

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

### Third night: follow-up checks of D1, D2 and D3 (2026-11-26/27)

Robert asked for further useful simulations while he was away. Seven checks, each aimed at a limit or open point listed
above. Queue scripts and their logs: `runs/pilot_teacher/night3/` (not committed). Analysis: `scripts/pilot_followup.py` ->
`results/summaries/pilot_teacher_followup.json`; figure: `scripts/make_followup_figure.py` ->
`results/figures/pilot_followup.png`. New options of `scripts/pilot_teacher.py`: `--group` (signals per correlated group,
default 5) and `--sigma_m` (SSWM mutation size, default 0.05); defaults reproduce all earlier runs. 131 new runs, none failed.

**D1, third teacher** (seed 300, tags `z_*`; 20 runs: K = 24 and 96, per method 3 starts and 2 extra repeats of start 0).
Weight correlation between two final networks, and difference of outputs on 256 new signals (tau_g), mean over pairs:

  | pair | K = 24: weights | K = 24: outputs | K = 96: weights | K = 96: outputs |
  | --- | --- | --- | --- | --- |
  | gradient descent, same start | 1.00 (3) | 0.11 | 1.00 (3) | 0.10 |
  | gradient descent, different starts | 0.84 (7) | 2.12 | 0.91 (7) | 0.63 |
  | SSWM, same start | 0.68 (3) | 3.46 | 0.68 (3) | 1.08 |
  | SSWM, different starts | 0.56 (7) | 3.97 | 0.64 (7) | 1.07 |
  | between methods, same start | 0.73 (11) | 3.36 | 0.75 (11) | 1.20 |
  | between methods, different starts | 0.65 (14) | 3.74 | 0.72 (14) | 1.22 |

- **Result:** the same ordering as on teachers 100 and 200. All 20 runs reached training log F -0.3. Held-out log F at K = 96:
  gradient descent -0.63, SSWM -0.60; sum of |W|: gradient descent 508 to 620, SSWM 860 to 970.

**D1, SSWM mutation size.** Question: SSWM runs from one start end in different networks (weight correlation 0.6) while
gradient descent runs do not (1.00). Is that spread a property of SSWM as such, or of the mutation size 0.05 (standard
deviation of one mutation; the only size used so far)? Runs: sizes 0.1, 0.025, 0.0125, 0.00625, 0.003125 on teacher 100 with
K = 24 (start 0 three times, start 1 once; at 0.003125 start 0 twice); sizes 0.025, 0.0125, 0.00625 with K = 96 (start 0 three
times, start 1 once; at 0.00625 start 0 twice and start 1 once); size 0.0125 on teachers 200 and 300 with K = 24 (start 0
three times, start 1 once). 37 runs, all reached training log F -0.3. Tags `ms*`, `ms96_*`, `yms*`, `zms*`. "vs GD" pairs an
SSWM run with the gradient descent runs of the earlier nights. Mean weight correlation (pairs):

  | teacher, K | size | steps | sum of abs(W) | two SSWM runs, same start | two SSWM runs, different starts | SSWM vs GD, same start | SSWM vs GD, different starts | output difference, two SSWM runs same start (tau_g) |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 100, 24 | 0.1 | 115,000 | 1230 | 0.45 (3) | 0.50 (3) | 0.62 (10) | 0.60 (10) | 5.24 |
  | 100, 24 | 0.05 | 89,200 | 995 | 0.58 (3) | 0.60 (7) | 0.74 (11) | 0.68 (14) | 3.64 |
  | 100, 24 | 0.025 | 84,000 | 828 | 0.81 (3) | 0.69 (3) | 0.84 (10) | 0.74 (10) | 2.84 |
  | 100, 24 | 0.0125 | 116,500 | 742 | 0.91 (3) | 0.79 (3) | 0.91 (10) | 0.79 (10) | 2.16 |
  | 100, 24 | 0.00625 | 187,500 | 695 | 0.97 (3) | 0.83 (3) | 0.96 (10) | 0.82 (10) | 1.51 |
  | 100, 24 | 0.003125 | 332,000 | 671 | 0.98 (1) | - | 0.98 (6) | 0.84 (4) | 1.16 |
  | 100, 24 | gradient descent | 12,000 | 635 | 1.00 (3) | 0.84 (7) | | | 0.16 |
  | 100, 96 | 0.05 | 187,000 | 803 | 0.61 (4) | 0.56 (24) | 0.69 (16) | 0.66 (48) | 1.12 |
  | 100, 96 | 0.025 | 161,000 | 694 | 0.65 (3) | 0.58 (3) | 0.74 (11) | 0.71 (21) | 0.80 |
  | 100, 96 | 0.0125 | 191,000 | 643 | 0.70 (3) | 0.61 (3) | 0.77 (11) | 0.69 (21) | 0.71 |
  | 100, 96 | 0.00625 | 258,000 | 574 | 0.89 (1) | 0.69 (2) | 0.87 (8) | 0.76 (16) | 0.54 |
  | 100, 96 | gradient descent | 16,000 to 119,000 | 494 | 1.00 (4) | 0.85 (24) | | | 0.18 |
  | 200, 24 | 0.05 | 126,800 | 984 | 0.57 (3) | 0.48 (7) | 0.68 (11) | 0.60 (14) | 4.53 |
  | 200, 24 | 0.0125 | 135,000 | 709 | 0.90 (3) | 0.70 (3) | 0.88 (10) | 0.75 (10) | 1.97 |
  | 300, 24 | 0.05 | 85,600 | 970 | 0.68 (3) | 0.56 (7) | 0.73 (11) | 0.65 (14) | 3.46 |
  | 300, 24 | 0.0125 | 110,500 | 717 | 0.92 (3) | 0.78 (3) | 0.92 (10) | 0.78 (10) | 1.86 |

- **Result:** the spread of SSWM is set by the mutation size. As mutations shrink, two SSWM runs from one start end in the
  same network (0.45 -> 0.98 over a 32-fold range of sizes), an SSWM run ends in the network that gradient descent reaches
  from that start (0.62 -> 0.98), SSWM runs from different starts become as similar as gradient descent runs from
  different starts (0.50 -> 0.83, against 0.84), and the excess total weight disappears (1230 -> 671, against 635). The same
  on three teachers. With 96 environments the approach is slower (0.61 -> 0.89 between sizes 0.05 and 0.00625).
- **Cost:** the number of steps to reach log F -0.3 is nearly flat from 0.1 to 0.0125 (84,000 to 116,500) and then about
  doubles per halving of the size. Size 0.0125 costs 1.3 times the steps of 0.05 at K = 24 and gives 0.91 instead of 0.58.
- **Reading:** at size 0.05 SSWM is a noisy version of the path that gradient descent takes, not a different search. What
  separates the two methods in this setting is the randomness of which mutation fixes, and it accumulates along the run
  (more steps, as with 96 environments, more spread). The D1 statement "the endpoint of gradient descent is set by its start,
  that of SSWM mostly by chance" holds at size 0.05 and stops holding below about 0.0125.
- **Limits:** one pair only at the smallest size of each K; runs stop at training log F -0.3; small network; no size below
  0.00625 at K = 96.

**D2, group size** (c = 0.7, alpha = 1, noise-free students, 5 seeds; tags `grp2_<seed>`, `grp10_<seed>`; group 5 is the main
grid). The pooled reference predicts that more signals in a group leave more to pool. log F, mean ± sd over 5 seeds:

  | signals per group | dense - sparse, students | pooled - single-signal reference | dense student - pooled reference | sparse student - single-signal reference |
  | --- | --- | --- | --- | --- |
  | 2 | +3.24 ± 1.36 | +5.04 ± 1.27 | -0.36 ± 1.27 | +1.44 ± 1.65 |
  | 5 | +7.73 ± 1.75 | +12.04 ± 2.96 | -0.48 ± 1.35 | +3.83 ± 2.46 |
  | 10 | +10.71 ± 2.85 | +16.25 ± 3.49 | -0.57 ± 0.57 | +4.97 ± 2.14 |

- **Result:** the dense advantage grows with the group size in every seed, as predicted. The dense student sits within
  about 0.5 of the pooled reference at every group size; the sparse student beats the single-signal reference by more as
  groups grow, which is why the simulated advantage is about two thirds of the one between references.
- With evolvable noise (seeds 100 and 200): gain, sparse / dense = 12.0 / 10.0 and 6.5 / 5.9 (group 2), 11.3 / 8.0 and 8.0 / 5.1
  (group 5), 11.6 / 7.5 and 7.1 / 4.9 (group 10): the dense wiring gains less, and the difference grows from 2 to 5 signals.

**D3, gain against the correlation** (alpha = 1; evolvable noise now also at c = 0.35 and 0.9, 5 seeds, both wirings; tags `c`
to `g`). Gain = log F with evolvable noise - noise-free, same seed; mean ± sd over 5 seeds; prediction = bet-hedging from
the teacher alone (single-signal mismatch for sparse, pooled mismatch for dense):

  | c | gain sparse: simulated | predicted | gain dense: simulated | predicted | sparse gain - dense gain: simulated | predicted | dense - sparse, noise-free | dense - sparse, with noise |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 0 | 10.64 ± 3.24 | 11.27 | 11.08 ± 3.32 | 11.27 | -0.44 ± 0.37 | 0.00 | -0.53 ± 0.14 | -0.09 ± 0.32 |
  | 0.35 | 11.06 ± 3.37 | 12.10 | 10.61 ± 3.14 | 10.23 | +0.45 ± 0.53 | +1.87 | +1.74 ± 0.73 | +1.28 ± 0.38 |
  | 0.7 | 11.37 ± 3.84 | 12.90 | 8.10 ± 2.73 | 6.68 | +3.26 ± 1.24 | +6.22 | +7.73 ± 1.75 | +4.46 ± 0.62 |
  | 0.9 | 11.25 ± 3.83 | 13.45 | 5.78 ± 2.05 | 3.83 | +5.46 ± 1.93 | +9.62 | +13.20 ± 2.88 | +7.73 ± 1.08 |

- **Result:** the sparse wiring gains about the same at every c; the dense wiring gains less the more it can pool. The
  difference grows with c in the mean and is positive in all 10 runs at c = 0.7 and 0.9 (4 of 5 at c = 0.35). Over the 40
  runs simulated and predicted gain correlate at 0.94 (root-mean-square difference 1.8); over the 20 seed pairs the
  simulated and predicted difference correlate at 0.96, with the simulated one about half the predicted.
- Noise closes part of the gap between the wirings but not all of it: with evolvable noise the dense wiring is still ahead
  by 4.5 (c = 0.7) and 7.7 (c = 0.9). Hedging does not replace pooling.

**D2/D3, three times longer training** (12,000 steps instead of 4,000; seeds 100 and 200; tags `L100`, `L200`).

  | seed | c | alpha | sparse | dense | dense - sparse | gain sparse | gain dense |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 100 | 0 | 0 | -0.24 -> -0.14 | -0.36 -> -0.09 | -0.12 -> +0.05 | | |
  | 100 | 0.7 | 0 | -0.26 -> -0.19 | -0.34 -> -0.10 | -0.08 -> +0.09 | | |
  | 100 | 0 | 1 | -30.84 -> -30.88 | -31.24 -> -30.85 | -0.41 -> +0.02 | 10.88 -> 10.84 | 11.35 -> 11.33 |
  | 100 | 0.7 | 1 | -31.15 -> -30.84 | -22.71 -> -22.63 | +8.44 -> +8.21 | 11.26 -> 11.16 | 7.98 -> 8.53 |
  | 200 | 0 | 0 | -0.07 -> -0.03 | -0.32 -> -0.08 | -0.25 -> -0.05 | | |
  | 200 | 0.7 | 0 | -0.12 -> -0.08 | -0.31 -> -0.07 | -0.19 -> +0.01 | | |
  | 200 | 0 | 1 | -23.24 -> -23.16 | -23.76 -> -23.55 | -0.52 -> -0.39 | 6.28 -> 6.23 | 6.56 -> 6.68 |
  | 200 | 0.7 | 1 | -24.62 -> -24.23 | -17.67 -> -17.23 | +6.96 -> +7.00 | 7.99 -> 7.71 | 5.06 -> 5.17 |

- **Result:** every headline number is unchanged within 0.6: the dense advantage under noisy correlated signals, and all
  gains from noise. With exact sensing both students move closer to 0 (-0.03 to -0.19 from -0.07 to -0.36).
- **One earlier statement changes:** "without correlation or without sensing noise the dense wiring is slightly behind
  (0.1 to 0.8)" was mostly the dense student being less converged after 4,000 steps. After 12,000 the difference is
  -0.05 to +0.09 with exact sensing and +0.02 and -0.39 at c = 0, alpha = 1.

**D3, 64 noise draws per training step** where the simulated gain fell short of the prediction (seed 100, sparse; tags
`s64a2`, `s64t05`). Gain with the final evaluation on 256 noise draws (in brackets: on 2,048 draws):

  | setting | predicted | 16 draws in training | 64 draws in training |
  | --- | --- | --- | --- |
  | alpha = 2, tau^2 = 1.5, c = 0 | 18.9 | 15.1 (16.0) | 15.6 (17.4) |
  | alpha = 1, tau^2 = 0.5, c = 0 | 55.6 | 41.3 (45.2) | 43.2 (48.6) |
  | alpha = 1, tau^2 = 1.5, c = 0.7 (earlier check) | 13.3 | 11.3 (11.7) | 12.1 (12.9) |

- **Result:** more draws in training and in the evaluation each recover a part; together they close 50 to 80% of
  the shortfall (to 8% below the prediction at alpha = 2, 13% at tau^2 = 0.5). The estimator accounts for half or more of the
  shortfall; the rest is not explained here (noise can only enter through sensors and promoters; saturating nodes).

**What these checks change in the summary above.**
- D1: confirmed on a third teacher. New: the difference between the methods at mutation size 0.05 is the randomness of
  SSWM's path, and it vanishes as mutations shrink. The hypothesis and the choice of mutation size for D1 need Robert's
  decision (a dose-response in the mutation size is now a sharper statement than a comparison at one size).
- D2: robust to group size (with the predicted dose-response) and to training length. Drop "dense slightly behind without
  correlation or noise".
- D3: the version of the second hypothesis that the data support ("the sparse wiring gains more from noise when signals
  are correlated") now has a dose-response in c, predicted from the teacher alone. Gains are robust to training length.
  The shortfall against theory at strong noise and tight tolerance is half or more an estimator effect.

### Runs for the presentation figures (2026-11-27 to 29)

Robert fixed the layout of the presentation figures on 2026-11-28 (D1 with 96 training environments; trajectories from a
shared start for D2 and D3). Scripts: `scripts/pilot_d1_batch.py`, `scripts/pilot_d1_talk.py`,
`scripts/pilot_shared_start.py`, `scripts/make_pres_figures.py` (figures `results/figures/pres_*.png`). Queue scripts and
logs: `runs/pilot_teacher/batch/`, `runs/pilot_teacher/talk/`.

**Changes to `scripts/pilot_teacher.py`** (defaults reproduce the earlier runs exactly):
- D1: `--batch` (environments per step; SSWM default all, gradient descent default 16), `--brep` (stream of the subsets, so
  that SSWM on subsets sees the subsets of the gradient descent run with the same start and stream), `--log_every`; the
  results also store the sensor weights and activity biases.
- D2/D3: `--dense_start sparse` (the dense student starts from exactly the sparse student's start: same weights on the
  E. coli edges, zero on all other edges); `--fine` (trajectory: evaluation every 10 steps to step 100, every 50 to 1,000,
  every 100 after; per evaluation the log F, the log F with noise switched off, the summed weight on E. coli and on other
  edges and the noise level of every regulator; and the log F of every training mini-batch);
  `--paired` (every run of a (c, alpha) trains on the same sequence of environments; without it the environment stream
  continues from the previous run of the process); `--ckpt_every` (save the training state every so many steps and continue
  from it; a continued run is bit-identical to an uninterrupted one, checked on a sparse run killed at step 150 of 300).
- Why `--ckpt_every`: from 2026-11-28 15:00 (the virtual machine resumed from sleep at that time) GPU runs froze three times
  within 25 minutes of GPU time (process at 100% CPU, GPU idle, no error; not caused by the training code or by
  `nvidia-smi`). The queue script kills a run that is silent for 2 minutes and restarts it. After the restart at 21:51 no
  further freeze occurred.

**D1, {gradient descent, SSWM} x {all environments, random 16 per step}** (teacher seed 100; `pilot_d1_batch.py`). Runs
stop at training log F -0.3 (SSWM on subsets: cap 600,000 steps at mutation size 0.05, 800,000 at 0.0125).

  | K | cell | runs | reached -0.3 | steps | final training log F | sum of absolute weights |
  | --- | --- | --- | --- | --- | --- | --- |
  | 24 | gradient descent, all | 3 | 3 | 12,000 | -0.28 | 634 |
  | 24 | gradient descent, 16 | 5 | 5 | 12,000 | -0.29 | 635 |
  | 24 | SSWM 0.05, all | 5 | 5 | 89,000 | -0.30 | 995 |
  | 24 | SSWM 0.05, 16 | 5 | 5 | 324,000 | -0.29 | 1,527 |
  | 24 | SSWM 0.0125, all | 4 | 4 | 117,000 | -0.30 | 742 |
  | 24 | SSWM 0.0125, 16 | 5 | 5 | 258,000 | -0.30 | 782 |
  | 96 | gradient descent, all | 3 | 3 | 72,000 | -0.29 | 495 |
  | 96 | gradient descent, 16 | 8 | 7 | 57,000 | -0.30 | 494 |
  | 96 | SSWM 0.05, all | 8 | 8 | 187,000 | -0.30 | 803 |
  | 96 | SSWM 0.05, 16 | 5 | 0 | 598,000 (cap) | -3.01 | 2,681 |
  | 96 | SSWM 0.0125, all | 4 | 4 | 191,000 | -0.30 | 643 |
  | 96 | SSWM 0.0125, 16 | 5 | 0 | 798,000 (cap) | -0.85 | 860 |

- Gradient descent ends at the same network with 16 or all environments per step (weight correlation 1.00 at K = 24 and 96).
- SSWM on subsets is slower and carries more weight; with 16 of 96 it does not reach -0.3 within the cap (still improving
  slowly: -3.5 at 300,000 steps, -2.8 at 600,000 at mutation size 0.05). Interpretation: each step selects among 256
  candidates on a noisy subset, so the fixed mutations overfit the current subset and later ones compensate. Smaller
  mutations reduce this (K = 24, size 0.0125: reaches -0.3 and ends at gradient descent's network, 0.92).
- Whether SSWM sees the same subsets as the gradient descent run it is compared with makes no difference (K = 96:
  0.88 against 0.87 at size 0.0125, 0.70 against 0.70 at size 0.05).
- The K = 96 subset runs did not reach -0.3, so their weight correlations are not at equal fitness with the other cells.

**D1 at 96 environments, for the figure** (`pilot_d1_talk.py`; teachers 100, 200, 300 for the pairs, teacher 100 for the
mutation size). Weight correlation of two final networks / output difference on 256 new signals in tau_g:

  | kind of pair | pairs | weight correlation | output difference |
  | --- | --- | --- | --- |
  | gradient descent, same start | 10 | 1.00 | 0.16 |
  | gradient descent, different starts | 38 | 0.86 | 0.87 |
  | SSWM vs gradient descent, same start | 38 | 0.72 | 1.11 |
  | SSWM vs gradient descent, different starts | 76 | 0.66 | 1.14 |
  | SSWM, same start | 10 | 0.62 | 1.04 |
  | SSWM, different starts | 38 | 0.55 | 1.11 |
  | gradient descent vs teacher (18 runs) | | 0.74 | 1.17 |
  | SSWM vs teacher (18 runs) | | 0.56 | 1.14 |

  Two runs did not reach -0.3 and are included (seed 100 gradient descent start 1: -0.36; seed 200 SSWM start 2: -0.51).

  | mutation size | runs | steps | sum of absolute weights | two SSWM runs, same start | SSWM vs gradient descent, same start | SSWM vs teacher |
  | --- | --- | --- | --- | --- | --- | --- |
  | 0.1 | 4 | 488,500 | 1,056 | 0.47 (3) | 0.64 (11) | 0.54 |
  | 0.05 | 8 | 187,000 | 803 | 0.61 (4) | 0.69 (16) | 0.58 |
  | 0.025 | 4 | 161,000 | 694 | 0.65 (3) | 0.74 (11) | 0.63 |
  | 0.0125 | 4 | 191,000 | 643 | 0.70 (3) | 0.77 (11) | 0.61 |
  | 0.00625 | 4 | 261,000 | 570 | 0.87 (3) | 0.87 (11) | 0.68 |
  | 0.003125 | 3 | 442,000 | 541 | 0.98 (1) | 0.93 (8) | 0.72 |
  | gradient descent | | | 494 | 1.00 (4) | | 0.75 |

- New: gradient descent networks are closer to the teacher's weights than SSWM networks (0.74 against 0.56), but equally
  far from the teacher's outputs on new signals (1.17, 1.14 tau_g).
- Long trajectories (start 0; tags `tr_gd96`, `tr_sswm96`, target -0.05): gradient descent reached -0.05 at 487,000 steps
  (new environments -0.16); SSWM ended at its cap of 2,000,000 steps at -0.103 (new environments -0.24). The figure shows
  both up to training log F -0.105 (gradient descent: 292,500 steps; SSWM: 1,877,000).

**D2/D3, dense student from the sparse student's start** (tags `c2`..`g2`, seeds 100 to 500; `pilot_shared_start.py`).
- Final log F of the dense student, new start minus old start: +0.11 ± 0.15 without evolvable noise (50 runs), +0.09 ± 0.15
  with (50 runs). No conclusion changes. Predicted against simulated gain from noise over the 80 runs with noisy sensing
  (both wirings): correlation 0.96.
- D2, dense minus sparse (mean ± sd over 5 seeds; old start in brackets): c 0, alpha 1: -0.47 ± 0.15 (-0.53); c 0.35,
  alpha 1: +1.87 ± 0.56 (+1.74); c 0.7, alpha 0.5 / 1 / 2: +3.85 ± 0.80 (+3.82) / +7.79 ± 1.73 (+7.73) / +7.77 ± 2.28
  (+7.59); c 0.9, alpha 1: +13.44 ± 2.88 (+13.20).
- D3, gain from evolvable noise at alpha = 1, sparse / dense (old dense start in brackets): c 0: 10.64 / 11.03 (11.08);
  c 0.35: 11.06 / 10.51 (10.61); c 0.7: 11.37 / 8.21 (8.10); c 0.9: 11.25 / 5.67 (5.78). Sparse minus dense: -0.39 ± 0.35,
  +0.55 ± 0.31, +3.16 ± 1.13, +5.58 ± 1.80.

**Trajectories** (seed 100, tag `tj100`, all four runs of a condition from the same start and on the same environments).
- D2 (c 0.7, alpha 1): the two wirings start at log F -105.0; the dense student separates after about step 100 and ends at
  -22.9 against -31.2. With c = 0 they end together (-31.1, -30.8).
- D3, noisy sensing (c 0.7, alpha 1): both wirings turn noise on between steps 30 and 100. The dense student peaks at about
  30 regulators with sensing (activity) noise above 0.3 and about 70 with expression (promoter) noise above 0.3 around
  step 150 to 200, and ends with 9 and 18; the sparse student stays near 7 to 9 and ends with 7 and 2. Final log F with the
  noise switched off: sparse -33.7 against -20.1 with it, dense -23.4 against -14.6.
- D3, exact sensing (c 0.7, alpha 0): the dense student uses noise only transiently (30 regulators with sensing noise and
  52 with expression noise above 0.3 at step 150, when it is ahead of its noise-free version by 4.8 in log F; no sensing
  noise above 0.3 after step 600, no expression noise after step 1,800). The sparse student, which learns faster, shows
  almost none (at most 2 and 6 regulators, none after step 150; never more than 0.3 ahead in log F).
- The median of the 248 stored sensing-noise values stays at the starting value 0.1 in the runs with noisy sensing. This
  is not an effect of training: sensing noise acts only on the 130 sensing regulators (`regulators_forward` ignores it on
  the other 118), so those 118 values never move from 0.1.
- Second seed (200, tag `tj200`, alpha 1, c 0.7 and 0): the same pattern. c 0.7: dense ends at -17.6 against -24.6 without
  evolvable noise; with it, the dense student peaks at 32 regulators with sensing noise and 66 with expression noise above
  0.3 and ends with 7 and 14, the sparse student peaks at 9 and 8 and ends with 8 and 2.
- The GPU queue (131 runs) finished on 2026-11-29 at 06:06.

**D1 figure versions by environments per step (2026-11-29).** The D1 figure compares gradient descent on a random 16 of the
96 environments per step with SSWM on all 96. Robert asked for versions in which both methods see the same number per step.
`scripts/pilot_d1_talk.py` now defines the versions (`VERSIONS`) and `scripts/make_pres_figures.py d1` draws each one whose
runs exist (header line on each figure: what each method uses per step, and the fitness at which networks are compared).
- "mixed" (`pres_d1_1.png`, `pres_d1_2.png`): as before.
- "all" (`pres_d1_all_*.png`): both on all 96. New runs: gradient descent on all 96 for teachers 200 and 300 (starts 0 to 2;
  tags `gdall_y`, `gdall_z`), teacher 100 starts 3 and 4 (`gdall_x_i34`; starts 0 to 2 are `bx_gdfull96`), and one long run
  to training log F -0.105 (`tr_gdall96`). Gradient descent on all environments has no randomness, so there are no pairs of
  runs from the same start.
- **To do, shelved by Robert:** "minibatch" (both on 16; compared at training log F -3.3, the level all SSWM runs on 16
  environments at mutation size 0.05 reach) and "minibatch_small" (SSWM size 0.0125 at the end of its 800,000 steps, gradient
  descent stopped at -0.85). The runs are listed in `runs/pilot_teacher/versions/queue.sh`; they were started and stopped
  after 8 minutes, and nothing of them was kept.
- Result of version "all" (3 teachers; 11 gradient descent and 18 SSWM networks, all at training log F -0.28 to -0.30
  except the one SSWM run at -0.51). Weight correlation / output difference in tau_g, version "mixed" in brackets:
  gradient descent, different starts 0.86 / 0.91 (0.86 / 0.87); SSWM vs gradient descent, same start 0.72 / 1.08
  (0.72 / 1.11); different starts 0.66 / 1.12 (0.66 / 1.14); gradient descent vs teacher 0.73 / 1.16 (0.74 / 1.17). The
  SSWM rows are the same runs in both versions. Mutation size, SSWM vs gradient descent from the same start: 0.64, 0.71,
  0.74, 0.76, 0.86, 0.92 from size 0.1 down to 0.003125 (mixed: 0.64, 0.69, 0.74, 0.77, 0.87, 0.93). Long gradient descent
  run on all 96: training log F -0.105 at step 324,500 (on 16 per step: 292,500), new environments -0.38 (-0.32).

**How much noise each wiring uses (2026-11-29; final networks with evolvable noise, alpha = 1).**
- Output genes: no output gene ends with promoter noise above 0.3 in any run (median 0.002, largest 0.03 to 0.06); a few
  reach about 1 to 1.7 around step 100 and decay. The noise that is kept sits in the regulators.
- Regulators (5 seeds; sparse c..g, dense c2..g2), number with noise s.d. above 0.3: sensing, sparse 5.4 to 6.4, dense 6.2
  to 10.4; expression, sparse 2.0 to 2.6, dense 13.4 to 15.8, with no trend of the sparse counts in c.
- Output side (from the saved networks, 256 environments x 128 draws): summed variance of the outputs caused by the noise,
  in units of tau^2, mean ± sd over seeds: c 0.35: sparse 37.3 ± 18.4, dense 37.4 ± 14.7 (5 seeds); c 0.9: sparse
  37.0 ± 16.6, dense 19.3 ± 6.0 (5 seeds); c 0 and 0.7 only on seeds 100 and 200 for the sparse student: c 0: 25.9 / 16.8
  against dense 34.8 / 18.0; c 0.7: 30.3 / 15.6 against dense 31.7 / 13.3. Directions of the noise covariance above
  tau^2: sparse 3 to 5, dense 2 to 4, one fewer in the dense student at c 0.7 and 0.9 in every seed.
- Reading: the dense student gains less from noise at c >= 0.7 (ratio of gains per seed 0.72 ± 0.05 at c 0.7, 0.50 ± 0.04
  at c 0.9; 1.04 ± 0.03 at c 0) but does not use fewer noisy regulators, and its output noise is clearly smaller only at
  c 0.9. "Dense networks gain less from noise" is supported; "use less noise" only at c 0.9.

**Step-size check for the speed of the two wirings (2026-11-29; tag `slow100`).** Sparse student trained with the dense
student's weight step size (Adam 0.001 instead of 0.01), exact sensing, c 0.7, seed 100, same start and environments as
`tj100`. Loss (-log F) on 256 new environments:

  | step | sparse 0.01 | sparse 0.001 | dense 0.001 |
  | --- | --- | --- | --- |
  | 100 | 5.5 | 82.6 | 21.8 |
  | 500 | 0.78 | 15.6 | 3.9 |
  | 1,000 | 0.47 | 6.3 | 1.2 |
  | 4,000 | 0.26 | 2.05 | 0.26 |

- The dense student's lag behind the sparse student in `tj100` is the step size: at the same step size the dense student is
  the faster one, and the sparse student has not converged after 4,000 steps.
- With evolvable noise the slow sparse student uses noise transiently, more than the dense student does: 35 regulators with
  sensing noise and 101 with expression noise above 0.3 at step 150 (dense: 30 and 52), when it is 23.7 ahead of its own
  noise-free version in log F (dense: 4.8); loss at step 100 69.1 against 82.6 without evolvable noise, at step 500 18.6
  against 15.6, at the end 2.25 against 2.05 (3 and 19 regulators still noisy; not converged). The sparse student at step
  size 0.01 shows almost none (at most 2 and 6). So transient use of noise is not a property of the wiring: it appears
  when a network is far from its target and its weights move slowly relative to its noise parameters (noise step size
  0.03 in every run).

**Notes from the figure review (2026-11-29, evening).**
- D1 mutation-size panel: size 0.05 had runs from five starts, the other sizes from two (starts 0 and 1), and the weight
  correlation of SSWM with gradient descent depends on the start (size 0.05: 0.60 to 0.73 on starts 0 and 1, 0.86, 0.62
  and 0.82 on starts 2, 3 and 4). The panel now uses only the starts run at every size (`pilot_d1_talk.py`): 0.64, 0.68,
  0.74, 0.76, 0.86, 0.92 from size 0.1 down to 0.003125 (version "all").
- The students do not sit on the references (alpha = 1, mean over 5 seeds, log F without evolvable noise): c 0: sparse
  -29.0, dense -29.5, reference -31.7; c 0.7: sparse -29.7 against "each signal alone" -33.6, dense -21.9 against "pooled"
  -21.3; c 0.9: sparse -29.2 against -34.1, dense -15.7 against -14.2. So the trained dense advantage is smaller than the
  difference between the references (7.8 against 12.2 at c 0.7) mainly because the sparse student beats the "alone"
  reference, not because the dense student falls short of pooling. The references feed the best estimate of the signals
  to the teacher; that is not the best response when the response is nonlinear, so they are not upper bounds. This also
  accounts for the direction of the misfit of the bet-hedging predictions, which are computed from the references'
  mismatch: the sparse student has less mismatch than its reference and gains less than predicted (11.4 against 12.8), the
  dense student slightly more and gains more (8.2 against 6.5). This replaces the earlier explanation that the dense
  student "recovers only two thirds of the pooling advantage".
- Outputs under the evolved noise (seed 100, c 0.7, alpha 1, 1,833 output genes): the noisiest output genes are the same in
  both wirings (slp, yhiM, mdtE, gadF, gadA; s.d. of log expression 1.1 to 1.8 within an environment, against tau = 1.22).
  Along the main direction of the noise the noise-free output misses the optimum across environments with s.d. 4.4 tau
  (sparse) and the cells of one environment spread with s.d. 3.9 tau. Draft of two candidate panels for D3 (d):
  `results/figures/draft_d3_panel_d_options.png`.

**Do the dense student's new connections pool the signals of a group? (2026-11-30; `scripts/pilot_pooling_edges.py` ->
`results/summaries/pilot_teacher_pooling_edges.json`).** Dense students from the shared start (tags c2..g2), alpha = 1, no
evolvable noise, 5 seeds. "Pooling" = using the other sensed signals of a group to estimate a signal (not the scaling of
each signal by 1/(1 + sigma_k^2), which both wirings do).
- Function (as in the mechanism checks, now for the new dense runs): mean pooling coefficient over pairs of different
  signals of one group 0.111 at c 0.7 (best pooled estimate: 0.112) and 0.000 at c 0; own-signal coefficient 0.36 against
  0.46.
- Weights: the 476,830 new connections are classified from the teacher's responses (a node responds to a signal if one unit
  of it changes the node by more than 0.05): "own" (source and target respond to a common signal; 14.2%), "pooling" (no
  common signal, but signals of one group; 7.3%), "other" (78.5%). Pooling connections: mean absolute weight 0.025 at c 0.7
  against 0.010 at c 0; share of the new weight 8.5% against 3.8%; sign as expected for pooling in 81% of those above 0.02
  at c 0.7 against 49% at c 0 (chance 50%). They are individually weak: seed 100, median 0.011, 3.5% above 0.1 (1,496
  connections; at c 0: 135), largest 0.64; the E. coli edges of the same student have median 0.074, the teacher's 0.5.
- Ablation (log F on the 256 evaluation environments; pooling coefficient):

  | network | c 0.7 | | c 0 | |
  | --- | --- | --- | --- | --- |
  | dense student | -21.90 | 0.111 | -29.48 | 0.000 |
  | without its pooling connections | -28.61 | 0.030 | -30.12 | -0.001 |
  | without as many "other" new connections, the largest ones | -41.61 | 0.110 | -49.60 | -0.001 |
  | without all new connections | -91.99 | 0.001 | -85.88 | -0.001 |
  | sparse student | -29.69 | | -29.01 | |

- Reading: removing the pooling connections removes most of the pooling (0.111 to 0.030) and 6.7 of the 7.8 units of the
  dense advantage at c 0.7, and costs 0.6 at c 0. Removing other new connections costs much more fitness at both c (the
  dense student also computes the basic map through new connections; 4.5 times more weight is removed) but leaves the
  pooling coefficient unchanged, so the loss of pooling is specific to the pooling connections.

**D1 mini-batch versions, and D3 panel (d) (2026-11-30, night).**
- Version "minibatch" (`pres_d1_minibatch_*.png`; tags `lv33_*`; teacher seed 100): both methods on a random 16 of the 96
  environments per step, every run stopped at training log F -3.3 (final values -3.30 to -3.22). Weight correlation /
  output difference (tau): gradient descent same start 1.00 / 0.32, different starts 0.84 / 2.15; SSWM (size 0.05) vs
  gradient descent, same start 0.70 / 3.42, different starts 0.67 / 3.48; SSWM same start 0.62 / 3.46, different starts
  0.63 / 3.48; vs teacher: gradient descent 0.69 / 3.23, SSWM 0.61 / 3.13. Mutation size (starts 0 and 1), SSWM vs gradient
  descent from the same start: 0.70 (0.05), 0.83 (0.025), 0.92 (0.0125), 0.96 (0.00625), 0.98 (0.003125); two SSWM runs from
  the same start: 0.62, 0.74, 0.87, 0.92, 0.96; sum of absolute weights 2,134, 950, 685, 601, 563 (gradient descent 530);
  steps to -3.3: 348,000, 183,000, 197,000, 307,000, 555,000 (gradient descent about 2,600). Size 0.1 did not reach -3.3
  within 800,000 steps (ended at -7.2) and is left out.
- Version "minibatch_small" (`pres_d1_minibatch_small_*.png`): SSWM size 0.0125 on 16 at the end of its 800,000 steps (-0.92
  to -0.78), gradient descent on 16 stopped at -0.85 (tags `lv085_gd96_*`): SSWM vs gradient descent, same start 0.88,
  different starts 0.81; SSWM same start 0.85; gradient descent different starts 0.87; vs teacher 0.73 and 0.71.
- Reading: with both methods on 16 environments per step the ordering is the same as with SSWM on all environments, and
  the convergence of SSWM to gradient descent with shrinking mutations is clearer (0.98 at the smallest size).
- D3 panel (d) (`scripts/pilot_gene_panel.py` -> `pilot_teacher_gene_panel.json`): one output gene under the evolved noise
  at c 0.9, alpha 1 (seed 100, tag tj100; the gene with the largest noise in the sparse network, slp; its main signal has
  sensing error s.d. 1.96). All environments: error of the mean 1.95 (sparse) against 1.44 (dense), spread of cells 1.80
  against 1.42, cells within tau 41% against 55%. Five seeds (sparse c..g, dense c2..g2), among output genes with noise
  above 0.5 in the sparse network (8 to 78 genes): the dense network has the smaller error of the mean in 100% and the
  smaller noise in 86 to 100%. At c 0.7 (seed 100): smaller error in 100%, smaller noise in 48%.
- GPU: unavailable to WSL from about 23:55 on 2026-11-29 ("GPU access blocked by the operating system"). The dense
  trajectory runs with the pooling ablation recorded (tag `tjp100`, `--ablate_pooling`) stopped at 1 of 4;
  `runs/pilot_teacher/versions/gpu_resume.sh` finishes them when the GPU returns. The run that is done (c 0, no evolvable
  noise) reproduces the `tj100` dense run exactly; loss without pooling connections 31.9 against 31.1 at the end.

**Control for the pooling ablation (2026-11-30).** How the ablation is computed: the dense student's connections in the
"pooling" class (a fixed set per seed, about 35,000 of the 476,830 new connections, chosen from the teacher's responses and
not from the student's weights) are set to zero, everything else including the noise levels is left as trained, and
log F is evaluated again without retraining. Deleting trained connections costs something whatever they do, so the
ablated curve lies slightly above the dense curve even with independent signals. Control (5 seeds, alpha = 1, no evolvable
noise, 512 new environments): removing the pooling connections costs 0.94 at c = 0 and 7.80 at c = 0.7; removing as many
randomly chosen "other" new connections costs 0.57 and 0.55 (they carry about twice the summed weight at c = 0 and about
the same at c = 0.7). The pooling-specific cost is therefore about 0.4 at c = 0 and 7.2 at c = 0.7.


### Pooling ablation: how it depends on the response threshold, and what it leaves out (2026-12-01)

- **Why:** Robert asked whether the definition of a pooling connection is sensible: the threshold 0.05 for "responds
  to a signal" is arbitrary, and the condition that source and target share no signal is not necessary for a
  connection to pool.
- **Run:** `scripts/pilot_pooling_threshold.py` (no training; the saved dense students of tags `c2` to `g2`, no
  evolvable noise, alpha = 1; evaluated on the CPU, whose 256 evaluation environments differ from those of the GPU
  runs, so the intact log F is -21.7 here against -21.9 in the results). Summary:
  `results/summaries/pilot_teacher_pooling_threshold.json`.
- **Threshold.** Cost = drop of log F when the class is set to zero; mean over 5 seeds; the control removes as many
  randomly chosen "other" connections.

  | threshold | pooling connections | own connections | cost, c = 0 | cost, c = 0.7 | control, c = 0.7 |
  | --- | --- | --- | --- | --- | --- |
  | 0.01 | 39,557 | 248,735 | 0.30 | 3.38 | 0.99 |
  | 0.02 | 45,356 | 179,143 | 0.49 | 4.84 | 0.90 |
  | 0.05 (results) | 34,990 | 67,521 | 0.93 | 8.09 | 0.53 |
  | 0.1 | 15,102 | 16,789 | 0.81 | 7.92 | 0.27 |
  | 0.2 | 2,390 | 1,365 | 0.19 | 3.36 | 0.05 |

- **Reading:** at every threshold the cost is 4 to 18 times larger at c = 0.7 than at c = 0 and well above the
  control, so the qualitative result does not depend on the threshold. The size does: about 8 at 0.05 and 0.1, 3 to 5
  at the extremes. At low thresholds most pairs of nodes share a signal, so pooling connections are reclassified as
  "own" and no longer removed; at high thresholds the class is too small (yet 2,390 connections, 0.5% of the new
  ones, still carry 3.4).
- **What the class leaves out** (it is "connections that can only act through pooling", not "all connections that
  pool"): (1) connections whose source carries both a signal the target already receives and another of the same
  group are classified as own. From `pilot_teacher_pooling_edges.json`: removing the own class lowers the pooling
  coefficient from 0.111 to 0.086 (removing the pooling class: to 0.030), but costs 14.4 at c = 0.7 and also 10.3 at
  c = 0, so it cannot serve as a test of pooling. (2) Two-step routes through a regulator that carries the signal
  only in the trained student (the classes are defined from the teacher). (3) The 87 E. coli connections of the
  pooling kind and any retuned E. coli weights. All three make the ablation an underestimate.
- **Consequence for the wording:** "6.7 of the 7.8 advantage" is specific to the threshold 0.05. Robust statement:
  connections that can only act through pooling account for roughly half to all of the dense advantage, depending on
  the threshold, and cost almost nothing when signals are independent. "Dense (no pooling)" in the figures means
  "pooling-only connections removed".
- Not yet done: the split of the pooling connections by kind of target (regulator or output node).

# Preparing the code for submission (2026-12-05)

No new training runs. The folder that is handed in is built by `scripts/make_submission.sh` (a copy without the
virtual environment, the raw runs, and git files) and was tested from a fresh install (Python 3.12, PyTorch 2.15, CPU
build): `pytest tests/`, `scripts/demo.py`, and `scripts/make_paper_figures.py`. Two problems appeared and were fixed.

- **Noise levels at a limit could not leave it under newer PyTorch.** `fitness.sigmas` clipped the log noise level
  with `torch.clamp`, and the training loops also clip the stored parameter after every step, so a level can sit
  exactly at a limit. The gradient of `torch.clamp` exactly at a limit is 1 in PyTorch 2.5.1 (used for all reported
  runs) and 0 in PyTorch 2.15, where such a level was therefore stuck (test `test_noise_at_the_limit_can_come_back`
  failed). `sigmas` now passes the gradient explicitly. Inside the range nothing changes: 40 training steps with
  evolvable noise under PyTorch 2.5.1 give bit-identical parameters with the old and the new function. The reported
  results are not affected.
- **`runs.git_state` failed outside a git repository** (five tests of the earlier design's run records). It now
  records "not a git repository" in the manifest.

