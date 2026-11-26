# GRN as a Neural Network: Project Spec

Nov 20, 2026 · @Robert

> **2026-11-26.** A proposed replacement, `docs/SPEC_v2.md` (teacher design, piloted in `docs/PILOT_LOG.md`), awaits Robert's review. This version stays in force and is kept until he confirms the new one.

## 1. Overview

**What we are doing.** We take the transcriptional regulatory network of *E. coli* from RegulonDB, treat it as a sparse feedforward neural network, and train it on synthetic environments in two ways: gradient descent (the machine-learning way, all parameters updated at once) and a strong-selection weak-mutation (SSWM) evolutionary process (one mutation fixed at a time).

**Why the analogy holds.** Each gene is a node. Its promoter sums signed, weighted inputs from the regulators bound to it and passes the sum through a saturating nonlinearity (transcription has a maximum rate). The weights and thresholds are tuned by an optimization process: evolution maximizing fitness, or training minimizing a loss. Our loss is the negative log-fitness.

**Why E. coli.** Not to make E. coli-specific claims. RegulonDB gives a real regulatory architecture of realistic size and sparsity (about 240 TFs, thousands of genes, known activating/repressing signs, known environmental sensors), and that is well within what ML tools can train.

**What makes this more than an ML exercise.** Machine learning emphasizes the performance of the fully trained model; an evolving population must also stay fit throughout adaptation. So in every comparison we track intermediate states (the fitness trajectory, how noise is used during training, the order of architectural changes) as well as final outcomes.

**Status.** Every decision below is provisional to the extent that implementation turns up problems. Any change is recorded in the decision log at the end.

## 2. Deliverables

| # | Question | Update rule | Network | What we expect |
| --- | --- | --- | --- | --- |
| D1 | Does the update rule change the solution found? SSWM changes one parameter at a time, gradient descent all at once. This is an epistasis question: does the mutation scheme lead to different weights and internal strategies, or only change fine detail and speed? | 2 x 2: {gradient descent, SSWM} x {all environments per step, a random mini-batch per step} | Scaled-down dense network (500 output nodes, 24 regulators), noise-free | On average SSWM follows the same gradient flow as gradient descent (section 8), so outputs should agree. Differences should appear as different internal routes (different TFs carrying the same information, different weights), more so when many solutions exist (K below capacity). |
| D2 | How many environments can the network fit at once (capacity K\*), as a function of how far the targets are from the network's original outputs, under three architecture modes? | Mini-batch gradient descent | Full pruned network | Capacity is finite only when the environment-specific shift exceeds the fitness tolerance; K\* is roughly set by output-gene in-degree (modes 1-2) or the number of signal-responsive TFs (mode 3); ordering mode 1 <= mode 2 < mode 3; nonlinear network far above the linear control. |
| D3 | How does the network use evolvable noise during training, below and above capacity, compared with an identical noise-free network? | Mini-batch gradient descent | Full pruned network | Noise used transiently below capacity and persistently above it; TF-level (correlated) noise preferred over output-gene noise; mode 3 uses TF noise more; timing depends on how fast noise adapts relative to the weights, and the order of adaptation may change the final state. |
| D4 | Does training on some environments generalize to held-out environments that share structure with them? | Mini-batch gradient descent | Full pruned network | Held-out signals close to training signals are partly predictable; distant ones are not. |

**Architecture modes** (D2-D4): mode 1 = RegulonDB edges only, signs fixed; mode 2 = RegulonDB edges only, signs free (weights may cross zero); mode 3 = dense, every edge from a regulator to a regulator in a later layer (skipping layers allowed) and from every regulator to every output node; no edges within a layer or backward. Layers are the levels of section 4 (22 hidden layers of regulators); all output nodes form one final layer.

**Out of scope:** recruiting new regulators. **Next-step extension for the write-up:** a recurrent network that keeps the feedback loops removed here (each phenotype a steady state of x = f(Wx + inputs), found by fixed-point iteration and trained by differentiating through the fixed point; brings convergence conditions, multiple stable states, oscillations).

## 3. Notation

| Symbol | Meaning |
| --- | --- |
| K | number of environments in a set |
| N\_out | number of output nodes scored by fitness (a merged group of output genes counts once, section 4) |
| s\_e | signal vector of environment e (enters sensing TFs and sigma factors) |
| theta\_e | target expression of the output genes in environment e |
| x, x^act | node value: log concentration (active log concentration for TFs), in units of the binding threshold |
| h | a node's regulatory input; x = beta + log sigma(h) |
| beta | log of maximal concentration over binding threshold, ln 10 |
| w, b | edge weights and transcription biases; w-bar, b-bar = sensor weights and activity biases |
| c | global initial weight scale (initial weight = sign x c) |
| eta\_i, zeta\_i | transcription and activity noise (D3 only); sigma\_i = their standard deviations |
| tau, tau\_g | per-gene standard deviation of the fitness Gaussian, tau = tau\_g sqrt(N\_out); tau\_g = 0.3 is the tolerated per-gene mismatch |
| x0(s) | output of the untrained network for signal s |
| Gamma | degradation rate (section 5 only; not the target knob gamma) |
| D, kappa | target displacement and its environment-specific squared part, in units of tau and tau^2; delta / tau and delta^2 gamma / tau^2 without clipping; D\_eff, kappa\_eff = the same on the clipped targets |
| delta, gamma | target knobs: total root-mean-square displacement from x0, and its environment-specific fraction |
| d\_e | mismatch x\_e - theta\_e; dbar\_e = norm(d\_e) / sqrt(N\_out) |
| K\* | capacity: largest K with mean log F > -1/2 |
| n\_eff | number of signal-responsive TFs (downstream of at least one sensor) |
| B | mini-batch size (environments per step) |
| rho | relative learning rate of noise parameters vs structural parameters |
| sigma\_m | SSWM mutation size |
| p | progress = 1 - (mean log F) / (initial mean log F); 1 means a perfect fit |
| p' | relative progress = (log F - initial log F) / (best log F - initial log F), where best = the highest log F any run reaches at that K; 1 means as good as the best run |

Note that sigma(.) is the logistic function, while sigma\_i and sigma\_m are standard deviations.

## 4. Network construction (module: Data & network)

**What RegulonDB provides** (release 14.5.1, 2026-11-11; files listed in data/raw/README.md): TF-target interactions with a sign (+, -, or dual) and an evidence level (weak, strong, confirmed); TF-effector relations (whether the effector activates or inactivates the TF); the gene(s) encoding each TF; sigma factors and the genes they transcribe. No interaction strengths and no expression levels.

- **Nodes.** One node per gene, except that output genes are merged into one node when they share an operon *and* have identical regulators, signs and sigma factors (a dual sign counts as its own sign category in this comparison). Such genes have the same inputs and initial weights, so one node represents them; the model cannot represent different outputs within a merged group. Genes of one operon whose inputs differ (e.g. through internal promoters) stay separate. Every TF and sigma factor keeps its own node, even if it shares an operon with other genes. A TF and the gene encoding it are one integrated node. A TF made of two different proteins (e.g. IHF from ihfA and ihfB) takes its transcription from one designated subunit gene, the one with the most regulators. Every TF in RegulonDB's TFSet is its own node, including complexes that share a gene with another TF (e.g. RcsB, RcsAB, RcsB-BglJ and GadRcs all use rcsB). A subunit gene that is not designated for any TF or sigma factor is dropped (it is represented by the TF node, not an output gene).
- **Edges.** Regulators are the TFs listed in TFSet plus the six alternative sigma factors; small RNAs, ppGpp and other regulatory proteins are excluded (stated simplification; they mostly act after transcription, and ppGpp has no coding gene). All evidence levels are kept; confidence "?" is treated as weak. Interactions with no recorded sign are dropped (20 TF edges in release 14.5.1). Dual-sign interactions get + or - at random once, then keep it (base seed 0; drawn once per merged group, after merging, and a single time when the network file is built, so every run uses the same initial network). The processed network file is plain text (TSV tables plus JSON metadata), committed to git.
- **Sensing TFs.** TFs with an allosteric effector, two-component response regulators (input = phosphorylation), and TFs that sense directly (e.g. FNR, SoxR). Environmental signals enter only through these and the sigma factors. One signal component per effector molecule: TFs sensing the same molecule share it, and a TF with several effectors has one sensor weight per molecule (spelling variants of one molecule are merged). A TF known only through its phosphorylated form has its own signal, with positive sign (no search for shared stimuli). Sensors missing from RegulonDB are added only when well established and easily cited; all other TFs without a recorded signal have no activity term. Sensor signs are + for an effector of the active conformation and - for the inactive one. Signals are symmetric around 0, so only relative signs among TFs sharing a molecule matter; only the shared molecules are checked. Where one molecule is listed with both signs (MetJ, ZntR, MntR, NikR, CueR), ZntR, NikR and CueR are set positive because their metal-bound form is listed as active; the sign is immaterial for MetJ and MntR, whose molecules act on no other TF (also set positive). **Pruning of signals** (when the network is built): a signal is removed if none of its sensing nodes is upstream of an output node (2 signals); signals that act on exactly the same nodes with the same signs, or with all signs flipped, enter the model through one combination only and are merged into one signal, named after one member (18 signals merged away, in 12 groups, each on a single TF). signals.tsv lists the members of every signal.
- **Sigma factors.** The six alternative sigma factors (sigma54, sigma38/S, sigma32, sigma28, sigma24/E, sigma19) are TF-like nodes, treated uniformly: a transcription term (their own gene, regulated by the TFs RegulonDB lists), an activity term driven by one dedicated signal component each (positive sign; stands for heat, envelope stress, stationary phase, etc.), and positive edges to every gene they transcribe, including the genes of other alternative sigma factors (subject to the cycle breaking below; self-loops removed). RegulonDB also lists RpoN (sigma54) as a TF; there is one sigma54 node, carrying its sigma factor edges plus the six repressive edges RegulonDB lists for RpoN (the only exception to the positive-edge rule). sigma70 stays implicit (absorbed into the biases), so rpoD is neither a regulator nor an output gene. Stated simplifications: no competition among sigma factors for RNA polymerase; a sigma factor's contribution is added to the target gene's single input h even when the gene has several promoters.
- **Feedforward ordering.** Remove self-loops, then break the remaining cycles by removing edges with this priority: (1) as few edges into sigma factors as possible, (2) as few edges in total as possible, (3) among ties, as few strong or confirmed edges as possible. Solved exactly (mixed-integer program, one per strongly connected component). One edge into a sigma factor must go, because sigma24 and sigma54 regulate each other. Optima need not be unique, so the removed edges are stored with the network and the solution is computed once. Report how many edges were removed. Fix the node ordering once and use it everywhere.
- **Output genes.** Genes that encode neither a TF nor a sigma factor; they never have outgoing edges. Genes with no regulator among the TFs and alternative sigma factors are excluded (their output could not vary across environments). After merging, each output node (a single gene or a merged group) has one target and counts once in N\_out.
- **Report when building:** the output-gene in-degree distribution (it bounds capacity in modes 1-2), n\_eff, the number of edges removed, and the number of genes before and after merging.

**Scaled-down network for D1.** 500 output nodes (after merging), 18 TFs and the six sigma factors. The number of TFs in bacterial genomes grows roughly with the square of the number of genes (van Nimwegen, Trends Genet. 2003); we apply that quadratic form to our curated network, 242 TFs / 1833^2 output nodes = 7.2e-5, so 500 output nodes give 18 TFs. This is scaled from the curated network, not from a genome-level law, and the result depends on what is counted (the 2654 genes before merging would give 9); the write-up states this explicitly. TFs: the 18 with the most targets (ties alphabetical). Outputs: 500 sampled uniformly from the output nodes they or the sigma factors regulate (base seed 0, random stream offset 8). Check that the degree distribution resembles the full network's.

**Processed network files** (data/processed/, described in its README): nodes.tsv (topological order), edges.tsv, removed\_edges.tsv, signals.tsv, sensors.tsv, network.json. The sensor links come from data/curated/sensor\_table.tsv (143 signals, 132 sensing nodes), pruned to 123 signals on 130 sensing nodes (141 links) as described above. Dual signs are drawn once per (regulator, target gene or merged group), so TF nodes sharing a gene receive the same sign.

## 5. Node model (module: Model core)

Node values are log concentrations x, measured in units of the binding threshold (biases start at 0, i.e. every threshold is one unit). A gene with transcription rate r\_max sigma(h) and degradation rate Gamma has steady state c = (r\_max / Gamma) sigma(h), so

```latex
x = \beta + \log\sigma(h) = \beta - \mathrm{softplus}(-h), \qquad \beta = \log(r_{\max}/\Gamma) = \ln 10
```

This is unbounded below (a repressed gene's log concentration falls linearly) and saturates at beta. The input h is linear in the regulators' log concentrations because a Hill function is a logistic function of log concentration (Bintu et al., Curr. Opin. Genet. Dev. 2005): the weight plays the role of an effective Hill coefficient, the bias the binding threshold, and repression is a negative weight. We use the standard summed form (one saturation per promoter).

Each TF is one node combining its transcription and its activity (active = total made x fraction active, additive in log space):

```latex
x_i^{\mathrm{act}} = \beta + \log\sigma\Big(\sum_j w_{ij}\, x_j^{\mathrm{act}} + b_i + \eta_i\Big) + \log\sigma\Big(\sum_k \bar w_{ik}\, s_k + \bar b_i + \zeta_i\Big)
```

- Non-sensing TFs have no activity term. Output genes have the transcription term only. Downstream nodes see x^act.
- **beta = ln 10 = 2.3** for all genes: a maximally expressed product sits 10 times above threshold. beta does not set the headroom for targets (x0 - beta = log sigma(h0) does not contain beta); together with c it sets each node's starting point on its sigmoid.
- **Initialization:** weights = RegulonDB sign x c, with the same c for sensor links; all biases 0; no per-node rescaling. c is chosen by the pilot in section 10 (RegulonDB gives signs, not strengths, so the magnitude is our unit choice).
- **Noise (D3 only):** transcription noise eta\_i on every node, activity noise zeta\_i on sensing TFs and sigma factors; Gaussian, mean zero, each with its own evolvable standard deviation, added before the nonlinearity. Trained as u = log sigma\_i (multiplicative steps, stays positive), clipped to \[1e-6, 10\], initial value 0.01.
- **Implementation:** weights stored as dense matrices times a fixed 0/1 mask of allowed edges (the three modes differ only in the mask); the forward pass goes level by level through the hierarchy order, one masked matrix multiply per level.

## 6. Fitness (module: Model core)

One fitness function for every run: the overlap of the population's output distribution with an isotropic Gaussian fitness peak around the target (peak height 1), averaged in log over environments, which alternate over time:

```latex
F_e = \mathbb{E}_{\text{noise}}\left[\exp\left(-\frac{\lVert x_{\text{out}} - \theta_e\rVert^2}{2\tau^2}\right)\right], \qquad \log F = \frac{1}{K}\sum_{e=1}^{K}\log F_e, \qquad \text{loss} = -\log F
```

With no noise this is the squared-L2 loss, log F\_e = -norm(d\_e)^2 / (2 tau^2), so noisy and noise-free runs share one scale ("no noise" = all noise levels fixed at 0).

**Width.** tau = tau\_g sqrt(N\_out) with tau\_g = 0.3, so that with no noise log F\_e = -dbar\_e^2 / (2 tau\_g^2): being fit means a root-mean-square mismatch per gene below 0.3 log units (a 35% expression change), whatever the network size. (The old rule tau = w / sqrt(N\_out) would tolerate only w / N\_out per gene, about 3e-4 for 1000 genes, too small to reach the nonlinearity.)

**Estimator with noise.** Output genes regulate nothing, so once the upstream noise xi (all noise on TFs and sigma factors) is fixed, the output-gene noises are independent and the fitness factorizes over genes. Each output gene's noise is integrated exactly by Gauss-Hermite quadrature (Q = 20 points), giving phi\_g(h\_g); only xi is sampled (S = 64 draws):

```latex
\hat F_e = \frac{1}{S}\sum_{s=1}^{S}\prod_g \phi_g\big(h_g^{(s)}\big), \qquad \phi_g(h) = \int \mathcal{N}(\eta;0,\sigma_g^2)\,\exp\left(-\frac{(\beta + \log\sigma(h+\eta) - \theta_{e,g})^2}{2\tau^2}\right)d\eta
```

Computed in log space (log-sum-exp). Brute-force sampling of all noise has a variance that grows exponentially with N\_out; this removes that part exactly (by the law of total variance it can never be worse). The effective sample size, ESS = (sum\_s u\_s)^2 / sum\_s u\_s^2 with u\_s = prod\_g phi\_g, is monitored and S raised if ESS < S/4. Everything is differentiable (upstream noise written as sigma times a standard normal). Tests: zero noise equals the L2 formula; agreement with brute-force Monte Carlo on a tiny network; agreement with the Gaussian closed form at small noise.

**Noise draws during training.** Fresh upstream draws every gradient step, independent for each environment, so the optimizer cannot fit particular draws (which would bias the evolved noise levels upward). A separate fixed evaluation set (S\_eval = 1024 draws per environment, drawn once per run, never used for gradients) is used for every logged and reported quantity.

## 7. Environments (module: Environments & experiments)

An environment is a pair (s\_e, theta\_e).

**Signals.** One component per effector molecule or phosphorylation signal (section 4) plus one per alternative sigma factor; each drawn from N(0,1) (a log concentration), then the vector normalized.

**Targets.** Defined entirely in output space, with no reference to what network changes would be needed:

```latex
\theta_e = \min\Big(x^0(s_e) + \delta\big[\sqrt{1-\gamma}\;\hat v + \sqrt{\gamma}\;\varepsilon_e\big],\ \beta\Big)
```

- v-hat: random unit vector in output space, one per realization, shared by all environments (the common shift).
- epsilon\_e: environment-specific part, a Gaussian process over signal space drawn independently for each output gene, with covariance (1/N\_out) exp(-norm(s\_e - s\_e')^2 / (2 l^2)), l = 0.5. Similar signals get similar targets; two random signals (about sqrt(2) apart) are nearly uncorrelated (correlation e^-4).
- delta: total root-mean-square norm of the displacement theta\_e - x0(s\_e), so a typical gene moves by delta / sqrt(N\_out). gamma: fraction of the squared displacement that is environment-specific. Independent parts add in quadrature, so delta is the total distance for every gamma.
- Targets above beta are clipped; record the clipped fraction and the target displacements: **D** = root-mean-square distance of the targets from x0 in units of tau, and **kappa** = its environment-specific squared part in units of tau^2. Without clipping D = delta / tau and kappa = delta^2 gamma / tau^2; **D\_eff** and **kappa\_eff** are the same quantities measured on the clipped targets (delta, gamma and tau are constants).

**Fit and capacity.** A network is fit to an environment set if the mean log F over the set exceeds -1/2. Capacity K\* is the largest K for which this holds. Secondary metric: the number of environments individually fit (log F\_e > -1/2).

**What to expect.** The common shift can be absorbed by the output biases alone, so at gamma = 0 every mode should be fit for every K; this is the optimizer check. Ignoring the environment-specific part costs delta^2 gamma / (2 tau^2), so capacity is finite only when delta sqrt(gamma) > tau. For an output gene with k regulators, the output is a monotone function of a linear combination of k regulators plus a bias, so it can match at most k + 1 arbitrary environment-specific values; for random targets a least-squares fit keeps a fraction (k+1)/K of their squared size. Hence

```latex
\overline{\log F} \approx -\frac{\delta^2\gamma}{2\tau^2}\left(1 - \frac{k+1}{K}\right) \;\Rightarrow\; K^* \approx \frac{k+1}{1 - \tau^2/(\delta^2\gamma)}
```

with k the typical output-gene in-degree in modes 1-2, and roughly n\_eff in mode 3 (only signal-responsive TFs vary across environments). A linear network is limited to about min(d, number of sensing nodes) + 1 environments (d = number of signals; a molecule can feed several nodes and a node can have several molecules); the nonlinearity raises this to about n\_eff + 1. **Validity condition.** The formula for K\* holds only when delta^2 gamma > tau^2. Otherwise, mean log F stays at or above -1/2 even if the environment-specific part is ignored entirely, so there is no finite capacity (K\* is unbounded) and the formula does not apply. For every (delta / tau, gamma) setting used, record kappa and kappa\_eff and whether each exceeds 1, and report them alongside the results.

These estimates ignore saturation, clipping and in-degree spread; they say where to look.

**Design.** Nested environment sets (the first K entries of one master list per realization); one realization of (v-hat, epsilon, signals) per setting unless a section says otherwise (D1 uses 3 repeats of the same environments). Fix tau, sweep delta and gamma, report results against kappa\_eff.

## 8. Training (module: Model core)

### Gradient descent

- **Mini-batch, everywhere; no momentum in D1.** Each step uses B = 16 environments drawn uniformly at random from the K, independently of previous steps (full batch when K <= 16). Biologically: a population meets a random sequence of environments, B per generation. The expected mini-batch gradient equals the full gradient, so the objective is unchanged.
- **Learning rate.** The largest rate at which log F on the full environment set never falls more than 0.05 below its best value so far (0.05 is provisional). A path unchanged by halving is not required.
- **Convergence and stopping.** At a constant learning rate, mini-batch updates keep fluctuating around the optimum with parameter variance about lr x V / (2 lambda) (V = mini-batch gradient variance, lambda = curvature; Mandt, Hoffman & Blei, JMLR 2017). Procedure: run until the mean evaluation log F over consecutive windows of 500 steps improves by less than 1e-4 (plateau); record that value as the fluctuating-environment fitness; then halve the learning rate and wait for a new plateau, up to 4 halvings. Capacity and all endpoint comparisons use the final state. A maximum step count is a safeguard. The step-down is a measurement device, not a biological claim.
- **Noise parameters (D3).** Relative learning rate rho = (step size for u = log sigma) / (step size for structural parameters), default 1, with D3 repeated at 0.1 and 10. Biologically rho is the ratio of mutational variance in noise levels to that in wiring (Lande equation), which is unknown; claims about noise use during adaptation are made only if they hold across all three values, otherwise reported as a function of rho.
- **Optimizer.** Plain gradient descent in D1 (Adam's per-parameter rescaling and momentum have no SSWM counterpart); Adam (Kingma & Ba, ICLR 2015) in D2-D4. Reason: at the largest rate allowed by the drop rule, plain gradient descent did not fit full mode 1 (K = 4) or mode 3 (K = 256) in 60,000 steps, 41 and 53 minutes; Adam fit them in under 100 seconds. Adam's learning rate must still be scanned under the drop rule.
- **Precision.** float32 for gradient descent, float64 for SSWM (see the GPU note in section 11).

### Architecture modes

- **Mode 1:** weights updated as in mode 2, then any weight whose sign flipped is set to zero, w <- s max(s w, 0) (projected gradient descent), so the sign constraint is the only difference from mode 2. Applies to RegulonDB edges, sensor links and sigma factor edges; biases free; a clipped weight can grow back. The number of weights held at zero is logged.
- **Mode 2:** weights unconstrained in sign.
- **Mode 3:** the sensor links stay those of the curated table (no new ones); new edges start at weight 0; no edge cost; mode 3 is the unconstrained reference. Every allowed weight becomes nonzero after the first step (its gradient is generically nonzero), so edge counts are not meaningful; only use is. An edge counts as absent if its magnitude is below 1% of c (this also applies to RegulonDB edges that shrink in modes 2-3). Use of new edges: main measure = ablation (set all new-edge weights to zero, report the drop in evaluation log F); also the share of total weight change on new edges and variation-weighted use, |w\_ij| x (std over environments of x\_j^act). The same ablation on the original edges measures reliance on old wiring.

### SSWM (D1 only; adapted from two\_layer\_model.py)

- **Mutations.** One parameter, chosen uniformly among all mutable parameters (edge weights in the mask, sensor weights, both bias types), changed by sigma\_m x N(0,1), with the same sigma\_m = 0.05 for all and for the whole run (no shrinking). Additive, so zero weights can become nonzero (a new edge) and signs can cross zero. No deletion mutations in the main runs. SSWM need not follow the gradient; linearity is measured, not required.
- **Step.** Draw 256 candidate mutations; of the beneficial ones, fix one with probability proportional to its gain in log F (Kimura fixation probability, about 2s). The gain is measured on all K environments (full-batch arm) or on the step's 16 (mini-batch arm). No deleterious fixation. No Gillespie clock (trajectories are compared by progress p).
- **Stopping (provisional).** Each D1 SSWM run is capped at 300,000 fixations; runs at the cap are reported as not converged. The cap is set by run time (about 40-45 minutes at K = 24, longer at larger K), not by theory.
- **Why SSWM and gradient descent should agree on average.** For a mutation delta on parameter k with gradient g\_k, the gain is about g\_k delta and the fixation weight max(g\_k delta, 0), so the expected displacement per fixation is proportional to g\_k sigma\_m^2 / 2: SSWM moves along the gradient on average (the Lande equation, Evolution 1979). Differences come from one parameter changing at a time, finite steps, and fluctuations, which can carry SSWM to different members of a family of equally fit solutions.

## 9. Experiments and measurements

### D1: SSWM vs gradient descent

- **Design:** noise-free, at K = 0.5, 0.75 and 1.0 times the measured mode-3 capacity of the D1 network, delta / tau = 2, gamma = 0.5. Methods {SSWM, gradient descent} x {all environments, a random 16} per step. The near-capacity cases matter most biologically, since a genome's TF count is expected to have evolved to roughly match its environmental demands. Near capacity the set of solutions shrinks (as for the perceptron), so similar endpoints there would reflect the landscape rather than a lack of path dependence; the smaller K values test whether divergence grows with the solution set.
- **Step-size controls:** not planned. Run later, only if a difference between the methods cannot be explained.
- **Runs: 24.** SSWM and gradient descent, all environments per step, 3 values of K, 3 repeats (18 runs); both methods with a random 16 environments per step, at K = 0.75 x capacity, 3 repeats (6 runs). Repeats: SSWM seeds; gradient descent from initializations perturbed by 1% of c (and different batch sequences). Results are reported as between-method differences relative to within-method spread.
- **Matched progress:** runs are compared at p' = 0.25, 0.5, 0.75, 0.9 and at the end. p itself cannot be used: K\* is defined by log F = -0.5, which is only p of about 0.68 at K = K\*, so high p does not exist near capacity. The best log F is known only after all runs at that K finish, so snapshots are saved at every 0.05 of p and the matching ones chosen afterward. A run that never reaches a given p' is reported as such.
- **Metrics, for every pair of runs:**
  - Function: per-gene root-mean-square output difference (units of tau\_g) on training signals and, more informatively, on held-out signals.
  - Internal representation, from the TF activities over training and held-out signals: TF-by-TF correlation (TFs have fixed identities) and linear CKA (Kornblith et al., ICML 2019), which ignores which TF carries which information. A gap between them means the same information is carried by different TFs. Since each TF has a fixed biological identity, this is a meaningful outcome: populations from the same ancestor reaching the same phenotype by different regulatory routes (compare the gene- and pathway-level convergence in parallel E. coli lines, Tenaillon et al., Science 2012).
  - Weights: distance from initialization and between runs (edge weights, sensor weights, biases separately); edge sets compared by the Jaccard index; sign flips; per-TF ablation importance compared by rank correlation.

### D2: capacity

- **Runs: 84.** For each of modes 1-3 and 7 settings of (delta / tau, gamma), one realization, search K (nested sets) for the capacity with about 4 tries; report K\* and the number of individually fit environments. Settings, with kappa = (delta / tau)^2 gamma: (1.5, 0.5) 1.1; (1.5, 1) 2.25; (2, 0.5) 2; (2, 1) 4; (3, 0.25) 2.25; (3, 0.5) 4.5; (3, 1) 9. Settings with kappa <= 1 are skipped (no finite capacity). The two with kappa = 2.25 test whether capacity depends on delta and gamma only through kappa. Results are plotted against kappa\_eff. A run may stop once it is fit. One realization means small differences can be chance; present only large effects.
- Linear-activation control (prediction: K\* near min(d, number of sensing nodes) + 1 vs near n\_eff + 1) and n\_eff computed from the network: only if time allows.
- Optimizer check at gamma = 0: done in pilot 3.
- Robustness at other B and tau\_g: only if a result looks fragile.

### D3: noise

- **Runs: 36**, one realization, delta / tau = 2, gamma = 0.5: 3 modes x K below, near and above K\* (from D2) x {noise fixed at zero, evolvable noise at rho = 0.1, 1, 10}. Present only large effects.
- Track fitness, its running minimum, and noise levels by type (TF transcription, TF activity, output gene) over time.
- **Why TF noise should help.** The K mismatch vectors span at most K of the N\_out gene directions. Noise confined to those directions gives the same benefit as isotropic noise at a fraction K / N\_out of the log-determinant cost, and TF noise is how the network produces confined noise (it reaches genes only through the TF-to-gene weights). Measure how well TF noise directions align with the residual mismatch; mode 3 should align better than modes 1-2.
- **Evaluation:** the fixed set (S\_eval = 1024) is evaluated every 10 steps for the first 500 steps, then every 100. The training estimate (S = 64 draws, that step's environments only) and the noise levels are logged at every step.
- **Path dependence.** TF noise reaches genes through the same weights that set the means, so the order in which structure and noise adapt (set by rho) may change the final state, not just the trajectory. Compare final states across rho: weights, the split of noise between TFs and output genes, and the alignment above.

### D4: generalization

- No new training: uses the saved networks of D2. Fitness on held-out signals as a function of distance to the nearest training signal. Reference: the best possible prediction given the training targets (the Gaussian-process conditional mean plus the common shift).

### Logging (all deliverables; defined once in the experiments module)

- Once per run: D, kappa, D\_eff, kappa\_eff and the clipped fraction (section 7).
- Scalars at every step (gradient descent) or fixation (SSWM): evaluation mean log F, its running minimum, progress p, number of individually fit environments, distance from initialization, sign flips, weights held at zero (mode 1), and for D3 summary noise levels.
- Full parameter snapshots: D1 at every 0.05 of p, about 20 log-spaced times, and the end. D2 mode 3 only at the start, p = 0.25, 0.5, 0.75 and 0.9 (where reached) and the end, because each is about 2 MB. D2 modes 1-2 and D3: the p checkpoints, about 20 log-spaced times, and the end.
- Edge-use and ablation metrics computed from snapshots after the run.

## 10. Open items and pilots

**Open:**

- Shelved, only if time allows: re-run mode 3 with the unregulated output genes included, to see which regulatory interactions are favored to develop.
- Maximum step and fixation counts.
- The SSWM cap is provisional.
- Before Adam is used in D2-D4: a learning-rate scan under the drop rule in modes 1-3 and with noise (priority).
- D1's K values need its measured mode-3 capacity, which is not measured yet.

**Pilots, before the main experiments:**

1. Global weight scale c: for c in {1, 0.5, 0.2, 0.1, 0.05}, about 1000 signals; measure the saturated fraction (share of node-signal pairs with h > 3, where the slope of log sigma is below 0.05) and signal sensitivity (spread of x0\_g(s) across signals; number of signal-responsive TFs). Choose the largest c with saturated fraction below 10% and clearly nonzero sensitivity (at least 90% of responsive output nodes with a standard deviation above 0.001 across signals) and no node with a mean x below -5 over the signals (the log-sigmoid has no floor, so chains of repression can drive nodes to unphysically low values). A finer grid was used between 0.4 and 1; result c = 0.7. Reason: too large a c saturates nodes and blocks signal flow, too small a c lets the signal fade with depth (Glorot & Bengio, AISTATS 2010).
2. Learning-rate selection (section 8).
3. Optimizer check at gamma = 0.
4. Adam pilot (section 8).
5. SSWM mutation size: compare sigma\_m = 0.05, 0.2 and a broad distribution (each mutation's standard deviation log-uniform in 0.005-0.5) at equal time budget. Linearity (actual change in log F vs the gradient prediction) is measured and reported, not required.
6. SSWM speed and precision: float64 on CPU vs incremental float32 on GPU (computing each mutation's fitness change from only the genes it affects avoids subtracting two nearly equal totals).
7. Estimator validation tests (section 6).

## 11. Codebase and workflow

- **Tools.** WSL2 in Visual Studio Code, with Claude Code working directly in the repository. PyTorch. Run locally first (Robert: NVIDIA GTX 16-series GPU via CUDA; one collaborator has a powerful PC); split sweeps across machines by config file; university cluster or UF HiPerGator only as a fallback. Note: consumer GTX GPUs run float64 far slower than float32 (pilot 6).
- **Every function and non-obvious line is commented**, since the code will be turned in.
- **Plan.** Robert builds the data module, the model core and the environment generator, then hands off. Who does what:

| Person | Work | Runs | Estimated time (laptop, GTX 1660 Ti) |
| --- | --- | --- | --- |
| Robert | D1 (SSWM and gradient descent); all results figures; shared code; D4 unless reassigned | 24 | SSWM about 4.5 h two at a time, gradient descent about 6 h on the GPU, both at K = 24; more at larger K |
| Sam | D2 (capacity); may start as soon as the Adam learning rate is settled | 84 | about 7.5 h at most if each run takes 10,000 steps (about 5 minutes) |
| Mateja | D3 (noise); needs K\* at (2, 0.5) from D2 for its final K, trial values before that | 36 | about 5.5 h; the 10 minutes per noisy run is a guess |
| D4 | whoever finishes first; Robert by default | 0 | minutes |

  The times are estimates from one machine and will change when the pilots finish; a faster computer needs less. Each person's Claude Code asks for their name once (CLAUDE.md) and works on that person's part.
- **Data that cannot go in git.** Raw runs go in one shared OneDrive folder (folder to be created by Robert before sharing the repository): grn-nn-runs/{D1,D2,D3,D4}/(config-hash)\_seed(seed)/ with config.yaml, manifest.json (owner, git commit, status, checksums), scalars.csv and snapshots/. Only the owner of a D-folder writes to it; only finished runs are copied, and they are never edited afterward. Robert reads everything and makes the figures. Small summaries (CSV or JSON) also go in git.
- **GitHub repository** holds everything needed to reproduce and understand the results, but not bulky outputs: source code, tests, a YAML config for every planned run or sweep, the processed network file, docs (this spec as docs/SPEC.md, docs/DECISIONS.md, CLAUDE.md), small result summaries (CSV/JSON tables) and figures. A config in git plus its seed regenerates any raw output. Work on a branch per module; Robert may merge directly while working alone, pull requests with one reviewer once collaborators join; a test for each interface.
- **CLAUDE.md** at the repository root holds the conventions (units, array shapes, signs, seeding, how to run tests, how to copy runs to OneDrive, "do not change an interface without updating SPEC.md"). Claude Code reads it at the start of every session, which keeps everyone's sessions consistent.
- **Run outputs.** Written to a local runs/ folder (excluded from git), one subfolder per run named by config hash + seed, containing the YAML config, scalar logs and snapshots. Finished runs are copied to a shared OneDrive folder with the same names: from WSL the synced OneDrive folder is at /mnt/c/Users/\<you>/OneDrive - \<University>/, so Claude Code can copy with cp or rsync. Never run simulations inside the OneDrive folder (slow, and sync conflicts with files still being written).

```
grn-nn/
  CLAUDE.md, README.md
  docs/            SPEC.md, DECISIONS.md
  data/raw/        RegulonDB files of the version used (or a download script)
  data/processed/  network file produced by the data module
  src/grnnn/       network.py, model.py, fitness.py, train_gd.py, sswm.py, envs.py, metrics.py
  configs/         one YAML per planned run or sweep
  scripts/         run_sweep.py, summarize.py, make_figures.py
  tests/
  results/         summaries/ and figures/ (committed)
  runs/            raw outputs (git-ignored)
```

| Module | Contents | Owner |
| --- | --- | --- |
| Data & network | RegulonDB parsing, pruning, acyclic ordering, sensor map, scaled-down D1 network | Robert |
| Model core | forward pass, nonlinearity, noise, fitness estimators, gradient descent trainer, SSWM engine | Robert first, then shared |
| Environment generator | signals and targets | Robert |
| Experiments | D1 and figures: Robert; D2: Sam; D3: Mateja; metrics and run logging: Robert |  see above |

## Decision log

| Date | Decision |
| --- | --- |
| 2026-11-20 | Log-sigmoid node model, summed input form; TF = one integrated node (transcription + activity) |
| 2026-11-20 | One overlap fitness for all runs; zero-noise limit = L2 loss; tau = w / sqrt(N\_out), w = 0.3 default |
| 2026-11-20 | Fit = mean log F over the environment set > -1/2; also count individually fit environments |
| 2026-11-20 | Signals \~ N(0,1) per component, normalized; targets above beta clipped |
| 2026-11-20 | Initial weights = sign x one global scale; biases 0 |
| 2026-11-20 | No SSWM in D3; no new regulators; D4 (generalization) included |
| 2026-11-20 | WSL + VS Code, GitHub, CLAUDE.md, all code commented; Model core includes optimizers |
| 2026-11-21 | Environment targets: agnostic output-space construction (common shift + Gaussian-process variable part per gene, l = 0.5), reported in (delta, gamma); nested sets; 5 realizations; linear-activation control and n\_eff added to D2 |
| 2026-11-22 | beta = ln 10; tau = tau\_g sqrt(N\_out) with tau\_g = 0.3 (replaces tau = w / sqrt(N\_out)); fix tau, sweep delta, report against delta / tau |
| 2026-11-22 | Alternative sigma factors included as TF-like nodes with one dedicated signal each (sigma54 uniform); sigma70 implicit; recurrent network noted as a next-step extension |
| 2026-11-22 | Keep all evidence levels (weak removed first when breaking cycles); global weight scale c chosen by a saturation / signal-sensitivity pilot, same c for sensor links |
| 2026-11-22 | Noisy-fitness estimator: Gauss-Hermite quadrature (Q = 20) over output-gene noise, Monte Carlo (S = 64) over upstream noise, effective sample size monitored (raise S if ESS < S/4) |
| 2026-11-22 | Fresh noise draws every gradient step (independent per environment); fixed evaluation set S\_eval = 1024 for all reported quantities; D1 noise-free |
| 2026-11-22 | Noise parameterized as log sigma (clipped to \[1e-6, 10\], sigma\_0 = 0.01); relative learning rate rho = 1 default, D3 repeated at 0.1 and 10 |
| 2026-11-22 | Mini-batch gradient descent, no momentum, everywhere; Adam only as a pilot comparison; D1 is a 2 x 2 design (gradient descent vs SSWM) x (full batch vs mini-batch); D3 includes path-dependence analysis across rho; learning-rate selection and precision settings accepted |
| 2026-11-22 | Fixed batch size B = 16 environments per step (independent of K), checked at B = 4 and 64 |
| 2026-11-22 | Stopping: windowed plateau rule (W = 500, threshold 1e-4), then up to 4 learning-rate halvings; K\* from the stepped-down state, constant-rate plateau also reported. SSWM analogue (shrinking mutation size) added to the shelved SSWM details |
| 2026-11-22 | Mini-batches drawn independently each step (no epochs) |
| 2026-11-22 | Adam pilot and switching criteria (Adam better by > 0.05 in final mean log F, or plain > 10x slower); D1 always plain gradient descent |
| 2026-11-22 | Mode 3: no edge cost; edge absent if \|w\| < 1% of c; new-edge use measured by ablation (main), weight-change share and variation-weighted use |
| 2026-11-22 | D1 metrics at three levels (label-aware vs label-free gap read as different regulatory routes to the same phenotype); 10-run baselines per arm; snapshots at progress p = 0.25, 0.5, 0.75, 0.9, end; logging scheme |
| 2026-11-22 | D1 network: N\_g about 1000 (N\_TF about 11) plus six sigma factors; may shrink N\_g while keeping about 17 regulators. D1 main result near capacity, delta / tau = 2, gamma = 0.5 (provisional) |
| 2026-11-22 | D1 at K = 0.5, 0.75, 1.0 x mode-3 capacity; baselines reduced to 5 runs per arm |
| 2026-11-22 | PyTorch; masked dense weights, level-by-level forward pass; run locally first (cluster as fallback); raw outputs in runs/ + OneDrive; git holds code, configs, network file, docs, summaries, figures |
| 2026-11-22 | SSWM mutations: additive Gaussian on one uniformly chosen parameter, same sigma\_m = 0.05 for all (linearity pilot), no deletion mutations in main D1 |
| 2026-11-22 | SSWM step: 256 candidates, fix one beneficial with probability proportional to its gain, no beneficial = plateau, same stopping and step-down as gradient descent; no Gillespie clock |
| 2026-11-22 | Mode 1 fixed signs enforced by clipping after each step (projected gradient descent); weights held at zero logged |
| 2026-11-22 | D1 baselines: 5 runs per arm (supersedes the 10-run entry above) |
| 2026-11-22 | Capacity formula holds only if delta^2 gamma > tau^2 (otherwise ignoring the environment-specific part already satisfies mean log F >= -1/2, so capacity is unbounded); the ratio delta^2 gamma / tau^2 is recorded and reported for every setting (Robert) |
| 2026-11-22 | gamma reserved for the environment-specific fraction; degradation rate renamed Gamma, to remove a symbol clash (Robert) |
| 2026-11-22 | Dual-sign draws use base seed 0 once, when the network file is built, so the initial network is fixed for all runs; processed network file stored as TSV plus JSON so it can be committed (Robert) |
| 2026-11-22 | Output genes merged into one node if they share an operon and have identical regulators, signs (dual as its own category) and sigma factors, because they are identical in the model; TFs and sigma factors never merged; a merged group has one target and counts once in N\_out; dual signs drawn once per group after merging; D1's about 1000 genes counted before merging (Robert) |
| 2026-11-22 | RegulonDB release 14.5.1 used, raw files committed unmodified in data/raw (Robert) |
| 2026-11-22 | Regulators = TFs in TFSet plus the six alternative sigma factors; small RNAs, ppGpp and other regulatory proteins excluded because they mostly act after transcription or have no coding gene (Robert) |
| 2026-11-22 | Unsigned TF edges (20) dropped because the model needs a sign; confidence ? treated as weak when breaking cycles (Robert) |
| 2026-11-22 | Regulation between alternative sigma factors included, subject to cycle breaking, self-loops removed (Robert) |
| 2026-11-22 | Every TFSet entry is its own node, including complexes sharing a gene; designated subunit = the gene with the most regulators; non-designated subunit genes dropped unless they encode another TF (Robert) |
| 2026-11-22 | One sigma54 node with its sigma factor edges plus RpoN's six repressive TF edges, to keep all data without duplicating sigma54 (Robert) |
| 2026-11-22 | Cycle breaking: fewest edges into sigma factors, then fewest edges in total, then fewest strong or confirmed edges; closest to the minimal set the spec asks for (Robert) |
| 2026-11-22 | Unregulated output genes excluded because their output cannot vary across environments; re-running mode 3 with them included is shelved for later (Robert) |
| 2026-11-23 | One signal per effector molecule, shared by the TFs sensing it, because it is more realistic; linear-control prediction becomes min(d, number of sensing nodes) + 1 (Robert) |
| 2026-11-23 | Missing sensors added only if well established and easily cited (no exhaustive literature search); other TFs without a recorded signal have no activity term; each phosphorylation-activated TF has its own signal (Robert) |
| 2026-11-23 | Sensor signs from RegulonDB; only shared molecules checked, because signals are symmetric and only relative signs matter; ZntR, NikR and CueR (both signs listed) set positive, as are MetJ and MntR, where the sign is immaterial (Robert) |
| 2026-11-23 | Sensor table approved as drafted (143 signals, 132 sensing nodes, ExuR keeps RegulonDB's sign for galacturonate): the aim is one fixed shared starting network, not exact biology (Robert) |
| 2026-11-23 | Branches merged straight into main while Robert works alone; pull requests resume when Robert says collaborators have joined (Robert) |
| 2026-11-23 | D1 network: 500 output nodes, 18 TFs (the most targets) and six sigma factors, from 242 / 1833^2 on the curated network, stated explicitly as not a genome-level law; outputs sampled with stream offset 8 (supersedes the 1000-gene entries) (Robert) |
| 2026-11-23 | Mode 3 keeps the curated sensor links, new edges start at 0; learning-rate pilot: no 100-step window raises the loss by more than 1%, at most 20,000 steps (Robert) |
| 2026-11-23 | Environment generator written by Robert with the model core, because the pilots need it (Robert) |
| 2026-11-23 | Mode 3: no in-layer or backward connections; edges to any later layer allowed (skips included) and to every output; gives an ordinary layered network and the same allowed edges for SSWM and gradient descent (Robert) |
| 2026-11-23 | Weight scale c = 0.7; rule extended with: 90% of responsive outputs vary by more than 0.001 and no node has mean x below -5, because c = 1 drives nodes to x = -65 (Robert) |
| 2026-11-23 | Learning rate: largest rate where log F on the full set never falls more than 0.05 below its best (replaces the window rule and the halving check, which favored rates too small to learn the environment-specific part) (Robert) |
| 2026-11-23 | SSWM mutation size: linearity reported, not required, because SSWM need not follow the gradient; test 0.05, 0.2 and log-uniform 0.005-0.5 (Robert) |
| 2026-11-23 | D1 run at two learning rates and two mutation sizes; D3 repeats one setting at half the learning rate, so method and step-size effects can be separated (Robert) |
| 2026-11-23 | Clipping reported through D, kappa and their values on clipped targets, D_eff and kappa_eff (delta, gamma and tau are constants) (Robert) |
| 2026-11-23 | Adam or plain for D2-D4 left open until a longer plain run; SSWM stopping rule left open until pilot curves exist (Robert) |
| 2026-11-23 | Adam for D2-D4, plain gradient descent for D1, because plain was slow (full mode 1) or stuck (full mode 3) while Adam fit in under 100 s; conditional on scanning Adam's learning rate under the drop rule, including mode 2 and the noisy setting (Robert) |
| 2026-11-23 | Provisional: SSWM mutation size starts at 0.2 and is halved when a step finds no beneficial candidate, up to 4 times; schedule to be tested (Robert) |
| 2026-11-23 | Provisional: D1 SSWM runs capped at 300,000 fixations and compared mainly at matched progress up to p = 0.9; runs at the cap reported as not converged (Robert) |
| 2026-11-23 | D1: 24 runs (3 repeats; random-16 arm at one K), sigma_m fixed at 0.05 with no shrinking (it worked in the pilots at K = 24); supersedes the 5 repeats, the shrinking schedule and the step-size controls (Robert) |
| 2026-11-23 | D1 compared at relative progress p' (best log F at that K = 1) instead of p, because capacity means log F = -0.5, only p = 0.68, so high p does not exist near capacity; snapshots every 0.05 of p (Robert) |
| 2026-11-23 | D1 and D3 use delta / tau = 2, gamma = 0.5 (Robert) |
| 2026-11-23 | D2: 84 runs, 7 (delta / tau, gamma) settings, no repeats, linear control and robustness checks only if time allows or needed; course project, so only large effects are presented (Robert) |
| 2026-11-23 | D3: 36 runs, one setting, no repeats, no half-rate control; evaluation every 10 steps to step 500 then every 100, training estimate and noise levels every step; D4 uses D2's networks (Robert) |
| 2026-11-23 | Roles: Robert D1 and all figures (and D4 by default), Sam D2 (fastest computer), Mateja D3 (Robert) |
| 2026-11-23 | Shared OneDrive folder layout and reduced D2 snapshots written into the spec as proposals, awaiting Robert's confirmation |
| 2026-11-24 | Shared OneDrive folder layout and reduced D2 snapshots confirmed; run logger and run script written (Robert) |
| 2026-11-25 | Signals pruned when the network is built: 2 dead signals removed (their sensors YebK and AlaS regulate nothing), 18 merged away because they act on the same single TF as another signal; 123 signals remain. The unit-signal responses showed 143 signals spanning fewer independent directions (Robert) |
