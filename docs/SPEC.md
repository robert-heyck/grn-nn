# GRN as a Neural Network: Project Spec

Robert Heyck, with Sam and Mateja · written Nov 26, 2026 · results complete and confirmed Nov 30, 2026.

This document is self-contained: the question, the model, the experiments, and what was found. Sections 4 to 8 define the network, the model and the training; section 9 lists the experiments and measurements; **section 10 gives the results**; section 11 says where everything is in the repository. Every set of runs is recorded in order, with tables and caveats, in `docs/PILOT_LOG.md`.

## 1. Overview

**What we are doing.** We take the transcriptional regulatory network of *E. coli* from RegulonDB, treat it as a sparse feedforward neural network, and train it on synthetic environments in two ways: gradient descent (all parameters updated at once) and a strong-selection weak-mutation (SSWM) evolutionary process (one mutation fixed at a time).

**Why the analogy holds.** Each gene is a node. Its promoter sums signed, weighted inputs from the regulators bound to it and passes the sum through a saturating nonlinearity (transcription has a maximum rate). The weights and thresholds are tuned by an optimization process: evolution maximizing fitness, or training minimizing a loss. Our loss is the negative log fitness.

**Why E. coli.** Not to make E. coli-specific claims. RegulonDB gives a real regulatory architecture of realistic size and sparsity (242 TFs, 6 alternative sigma factors, 1,833 output nodes, known activating and repressing signs, known environmental sensors), which ML tools can train easily.

**The design in one paragraph.** A *teacher* network with the E. coli wiring and random weight sizes defines, for every environment, the best expression pattern: the optimum is the teacher's output for the true signals. A *student* network does not see the true signals: it senses each one with noise. Students start far from the teacher (small random weights) and learn from a continuing supply of fresh environments. A student has either the sparse E. coli wiring or a dense wiring. In D3 each node of the student also has a noise level that can evolve.

**Results in three sentences.** (D1) SSWM and gradient descent find the same network when mutations are small; with large mutations SSWM's endpoint is set by chance. (D2) A densely wired network does better than the sparse E. coli wiring exactly when signals are sensed with error and are correlated, because its new connections pool the signals. (D3) Noise in gene expression is kept when sensing is unreliable, by the amount bet-hedging theory predicts, and the network that can pool gains less from it.

**History.** An earlier design (random targets; how many environments a network can fit) was replaced by this one on 2026-11-26, because it made the questions about counting, not learning. Its pilots are in `docs/PILOT_LOG_v1.md`.

## 2. Deliverables

| # | Question | Update rule | Network | Hypothesis, and what was found |
| --- | --- | --- | --- | --- |
| D1 | Does the update rule change the solution found? SSWM changes one parameter at a time, gradient descent all at once. | SSWM and plain gradient descent | Scaled-down network (500 output nodes, 24 regulators), dense student, no noise anywhere, a fixed set of 96 environments | *Hypothesis:* two final networks differ more when they come from different methods than from the same method. *Found:* true against gradient descent's reproducibility, false against SSWM's own: SSWM runs differ from each other as much as from gradient descent. The difference is set by the mutation size and vanishes as it shrinks (dose-response) |
| D2 | When does a dense wiring do better than the sparse E. coli wiring? | Mini-batch gradient descent (Adam) | Full network; student sparse or dense; no evolvable noise | *Hypothesis:* the dense student is ahead only when signals are both noisy ($\alpha > 0$) and correlated ($c > 0$), its advantage grows with $c$, and the reason is pooling of the sensed signals of a group. *Found:* all three hold |
| D3 | When does noise in gene expression evolve, and how much does it help? | As D2 | The D2 runs repeated with evolvable noise levels | *H1:* noise evolves only when sensing is noisy, and its benefit follows the bet-hedging prediction computed from the teacher alone. *H2:* with correlated signals the sparse student gains more from noise than the dense one; with independent signals they gain the same. *Found:* both hold |

**On H2.** It was first stated as "the sparse student evolves *more noise*". That version is not supported: the dense student has as many noisy regulators, and its output noise is clearly smaller only at $c = 0.9$. What differs in every seed is the *gain*.

**Wirings.** *Sparse*: RegulonDB edges only, weights free to change sign. *Dense*: every edge from a regulator to a regulator in a later level (skipping levels allowed) and from every regulator to every output node; no edges within a level or backward. In both, the sensor links are those of the curated table: signals enter only where E. coli has a sensor. Levels are those of section 4 (22 levels of regulators; all output nodes form one final layer).

**Out of scope:** recruiting new regulators or sensors; capacity; fixed-sign weights. **Next-step extension for the write-up:** a recurrent network that keeps the feedback loops removed here.

## 3. Notation

Every symbol used below. Logs are natural logs.

| Symbol | Meaning |
| --- | --- |
| $d$ | number of signals: 123 in the full network, 21 in the D1 network |
| $R$, $G$ | number of regulators (248 = 242 TFs + 6 sigma factors; D1: 24) and of output nodes (1,833; D1: 500) |
| $\sigma(\cdot)$ | the logistic function $1/(1+e^{-h})$. Standard deviations are never written with a bare $\sigma$ in this document |
| $s_k$ | true value of signal $k$ in an environment; variance 1, mean 0 |
| $\tilde s_k$ | sensed value of signal $k$: $s_k$ plus sensing noise (section 7) |
| $c$ | correlation between two true signals of the same group (0, 0.35, 0.7 or 0.9) |
| $\alpha$ | overall scale of the sensing noise (0, 0.5, 1 or 2); $\alpha = 0$ means signals are sensed exactly |
| $r_k$ | relative sensing noise of signal $k$, fixed for each signal, between 1/3 and 3 |
| $\nu_k$ | standard deviation of the sensing noise of signal $k$: $\nu_k = \alpha r_k$ (called `sigma_k` in the pilot code and log) |
| $\hat a_i$ | value of regulator $i$: log of its active concentration, relative to the reference state (section 5) |
| $\hat x_g$ | value of output node $g$: log concentration relative to the reference state |
| $h_i$, $u_i$ | a node's regulatory input and a sensing node's activity input (section 5) |
| $w_{ij}$, $b_i$ | weight of regulator $j$ on node $i$ (row = target, column = source) and the bias of node $i$'s promoter |
| $\bar w_{ik}$, $\bar b_i$ | weight of signal $k$ on sensing node $i$ and that node's activity bias |
| $\theta$ | optimum: the teacher's output $\hat x^{\text{teacher}}(s)$ for the true signals |
| $\tau^2$ | tolerance of the fitness function, in squared log units summed over all output nodes (section 6); 1.5 in the full network |
| $F$, $\log F$ | fitness in one environment and its log; "log F" of a run always means the average of $\log F$ over environments |
| $\eta_i$, $\zeta_i$ | evolvable noise added to $h_i$ (promoter noise, every node) and to $u_i$ (sensor noise, sensing nodes); D3 only |
| $\varsigma^{\eta}_i$, $\varsigma^{\zeta}_i$ | their standard deviations, the quantities that evolve |
| $\lambda_i$ | variance, over environments, of the mismatch between a network's output and the optimum along direction $i$ of output space (eigenvalue of the mismatch covariance; section 9) |
| $K$ | number of environments in a fixed set (D1 only; 96 in the results, 24 in some checks) |
| $\sigma_m$ | SSWM mutation size: standard deviation of the change of one parameter (D1) |
| $\tau_g$ | tolerance per output node, $\tau_g = \tau/\sqrt{G}$; used only as a unit for output differences |
| gain | $\log F$ of a run with evolvable noise minus $\log F$ of the run without it, same seed and setting |
| seed | one number that fixes the teacher, the grouping of signals, the $r_k$, and the student's start |

## 4. Network construction (module: Data & network)

**What RegulonDB provides** (release 14.5.1, 2026-11-11; files listed in data/raw/README.md): TF-target interactions with a sign (+, -, or dual) and an evidence level (weak, strong, confirmed); TF-effector relations (whether the effector activates or inactivates the TF); the gene(s) encoding each TF; sigma factors and the genes they transcribe. No interaction strengths and no expression levels.

- **Nodes.** One node per gene, except that output genes are merged into one node when they share an operon *and* have identical regulators, signs and sigma factors (a dual sign counts as its own sign category in this comparison). Such genes have the same inputs and initial weights, so one node represents them; the model cannot represent different outputs within a merged group. Genes of one operon whose inputs differ (e.g. through internal promoters) stay separate. Every TF and sigma factor keeps its own node, even if it shares an operon with other genes. A TF and the gene encoding it are one integrated node. A TF made of two different proteins (e.g. IHF from ihfA and ihfB) takes its transcription from one designated subunit gene, the one with the most regulators. Every TF in RegulonDB's TFSet is its own node, including complexes that share a gene with another TF (e.g. RcsB, RcsAB, RcsB-BglJ and GadRcs all use rcsB). A subunit gene that is not designated for any TF or sigma factor is dropped (it is represented by the TF node, not an output gene).
- **Edges.** Regulators are the TFs listed in TFSet plus the six alternative sigma factors; small RNAs, ppGpp and other regulatory proteins are excluded (stated simplification; they mostly act after transcription, and ppGpp has no coding gene). All evidence levels are kept; confidence "?" is treated as weak. Interactions with no recorded sign are dropped (20 TF edges in release 14.5.1). Dual-sign interactions get + or - at random once, then keep it (base seed 0; drawn once per merged group, after merging, and a single time when the network file is built, so every run uses the same initial network). The processed network file is plain text (TSV tables plus JSON metadata), committed to git.
- **Sensing TFs.** TFs with an allosteric effector, two-component response regulators (input = phosphorylation), and TFs that sense directly (e.g. FNR, SoxR). Environmental signals enter only through these and the sigma factors. One signal component per effector molecule: TFs sensing the same molecule share it, and a TF with several effectors has one sensor weight per molecule (spelling variants of one molecule are merged). A TF known only through its phosphorylated form has its own signal, with positive sign (no search for shared stimuli). Sensors missing from RegulonDB are added only when well established and easily cited; all other TFs without a recorded signal have no activity term. Sensor signs are + for an effector of the active conformation and - for the inactive one. Signals are symmetric around 0, so only relative signs among TFs sharing a molecule matter; only the shared molecules are checked. Where one molecule is listed with both signs (MetJ, ZntR, MntR, NikR, CueR), ZntR, NikR and CueR are set positive because their metal-bound form is listed as active; the sign is immaterial for MetJ and MntR, whose molecules act on no other TF (also set positive). **Pruning of signals** (when the network is built): a signal is removed if none of its sensing nodes is upstream of an output node (2 signals); signals that act on exactly the same nodes with the same signs, or with all signs flipped, enter the model through one combination only and are merged into one signal, named after one member (18 signals merged away, in 12 groups, each on a single TF). signals.tsv lists the members of every signal.
- **Sigma factors.** The six alternative sigma factors (sigma54, sigma38/S, sigma32, sigma28, sigma24/E, sigma19) are TF-like nodes, treated uniformly: a transcription term (their own gene, regulated by the TFs RegulonDB lists), an activity term driven by one dedicated signal component each (positive sign; stands for heat, envelope stress, stationary phase, etc.), and positive edges to every gene they transcribe, including the genes of other alternative sigma factors (subject to the cycle breaking below; self-loops removed). RegulonDB also lists RpoN (sigma54) as a TF; there is one sigma54 node, carrying its sigma factor edges plus the six repressive edges RegulonDB lists for RpoN (the only exception to the positive-edge rule). sigma70 stays implicit (absorbed into the biases), so rpoD is neither a regulator nor an output gene. Stated simplifications: no competition among sigma factors for RNA polymerase; a sigma factor's contribution is added to the target gene's single input h even when the gene has several promoters.
- **Feedforward ordering.** Remove self-loops, then break the remaining cycles by removing edges with this priority: (1) as few edges into sigma factors as possible, (2) as few edges in total as possible, (3) among ties, as few strong or confirmed edges as possible. Solved exactly (mixed-integer program, one per strongly connected component). One edge into a sigma factor must go, because sigma24 and sigma54 regulate each other. Optima need not be unique, so the removed edges are stored with the network and the solution is computed once. Report how many edges were removed. Fix the node ordering once and use it everywhere.
- **Output genes.** Genes that encode neither a TF nor a sigma factor; they never have outgoing edges. Genes with no regulator among the TFs and alternative sigma factors are excluded (their output could not vary across environments). After merging, each output node (a single gene or a merged group) has one target and counts once among the $G$ output nodes.
- **Report when building:** the output-node in-degree distribution, the number of edges removed, and the number of genes before and after merging.

**Scaled-down network for D1.** 500 output nodes (after merging), 18 TFs and the six sigma factors. The number of TFs in bacterial genomes grows roughly with the square of the number of genes (van Nimwegen, Trends Genet. 2003); we apply that quadratic form to our curated network, 242 TFs / 1833^2 output nodes = 7.2e-5, so 500 output nodes give 18 TFs. This is scaled from the curated network, not from a genome-level law, and the result depends on what is counted (the 2654 genes before merging would give 9); the write-up states this explicitly. TFs: the 18 with the most targets (ties alphabetical). Outputs: 500 sampled uniformly from the output nodes they or the sigma factors regulate (base seed 0, random stream offset 8). Check that the degree distribution resembles the full network's.

**Processed network files** (data/processed/, described in its README): nodes.tsv (topological order), edges.tsv, removed\_edges.tsv, signals.tsv, sensors.tsv, network.json. The sensor links come from data/curated/sensor\_table.tsv (143 signals, 132 sensing nodes), pruned to 123 signals on 130 sensing nodes (141 links) as described above. Dual signs are drawn once per (regulator, target gene or merged group), so TF nodes sharing a gene receive the same sign.

How the sensor table was curated is in `docs/CURATION.md`.

## 5. Node model (module: Model core)

**The model.** A gene with maximal transcription rate $r_{\max}$, degradation rate $\Gamma$ and promoter input $h$ has steady-state concentration $(r_{\max}/\Gamma)\,\sigma(h)$. The input $h$ is linear in the regulators' log concentrations because a Hill function is a logistic function of log concentration (Bintu et al., Curr. Opin. Genet. Dev. 2005): a weight plays the role of an effective Hill coefficient, a bias the binding threshold, and repression is a negative weight. We use the summed form (one saturation per promoter). A TF is one node combining how much of it is made (transcription) and which fraction is active (set by its signals); the two multiply, so their logs add.

**Reference state and units.** The *reference state* is the base network (all biases zero) with every signal at zero. All node values are log concentrations measured relative to it:

$$\hat a_i = \log\big(2\,\sigma(h_i)\big) + \log\big(2\,\sigma(u_i)\big), \qquad h_i = \sum_j w_{ij}\,\hat a_j + b_i + \eta_i, \qquad u_i = \sum_k \bar w_{ik}\,\tilde s_k + \bar b_i + \zeta_i$$

$$\hat x_g = \log\big(2\,\sigma(h_g)\big), \qquad h_g = \sum_j w_{gj}\,\hat a_j + b_g + \eta_g$$

- The first line is a regulator $i$; the sums run over the regulators $j$ acting on it and the signals $k$ it senses. A regulator without a sensor has no second term (it contributes 0, not $\log\tfrac12$). The second line is an output node $g$, which has a promoter term only.
- $\eta$ and $\zeta$ are the evolvable noise of D3 (section 8); they are zero everywhere else.
- In the reference state every $h$ and $u$ is zero, so every $\hat a_i$ and $\hat x_g$ is zero: every promoter runs at half its maximum and every sensor is half active. A zero bias therefore means "threshold at the reference level", and a weight acts where the nonlinearity is neither saturated nor silent.
- Values are bounded above: $\hat x_g \le \log 2$ (twice the reference level is the maximum) and $\hat a_i \le 2\log 2$ for a sensing regulator. They are not bounded below: a repressed gene's log concentration falls linearly with its input.
- **Implementation note.** `grnnn.model` computes this when `model.CENTERED = True`. The output nodes are then returned with a constant offset ($\ln 10 - \ln 2$ is added to every $\hat x_g$); optimum and student output come from the same code, so the offset cancels in every fitness.

**Base network.** Weights = RegulonDB sign $\times 1$, sensor weights = sign $\times 1$, all biases 0. It is used for the network figure and the viewer (`results/viewer`), and its signs define the teacher. With these conventions one unit of a single signal moves a typical affected gene by 0.2 to 0.35; 12.8% of (signal, gene) pairs respond at all; a few hub signals (cAMP, ppGpp, oxygen, the sigma factor signals) move most genes.

**Weights as matrices.** Dense matrices times a fixed 0/1 mask of allowed edges (the two wirings differ only in the mask); the forward pass goes level by level, one masked matrix multiplication per level.

## 6. Fitness (module: Model core)

One fitness function for every run: the overlap of the population's output distribution with a Gaussian peak of height 1 around the optimum,

$$F = \mathbb{E}_{\eta,\zeta}\left[\exp\left(-\frac{\lVert \hat x - \theta\rVert^2}{2\tau^2}\right)\right], \qquad \log F \text{ of a run} = \text{average of } \log F \text{ over environments}, \qquad \text{loss} = -\log F$$

where $\hat x$ is the vector of the $G$ output values, the expectation is over the evolvable noise (individuals of one population differ by it), and the average over environments is of the log because environments follow each other in time. Without evolvable noise, $\log F = -\lVert \hat x - \theta\rVert^2/(2\tau^2)$: the squared distance to the optimum in units of $2\tau^2$.

**Tolerance.** $\tau^2$ is compared with squared distances summed over all output nodes. Let $S^2$ be the variance of the optimum over environments, summed over output nodes (how far the optimum moves). A network that ignores all signals has $\log F = -S^2/(2\tau^2)$.
- Full network: $\tau^2 = 1.5$ for every seed. $S^2$ is about 130 to 220 depending on the seed and on $c$, so ignoring the signals gives $\log F \approx -45$ to $-74$, and a perfect match gives 0. Per output node this is $\tau_g = \sqrt{1.5/1833} = 0.029$ log units, about a sixth of an output node's typical variation over environments (0.17 to 0.20): a strict tolerance, chosen so that $\log F$ spans a wide range between "ignores the signals" and "perfect".
- D1 network: $\tau^2 = S^2/100$, with $S^2$ measured on 256 held-out environments of that teacher, so that ignoring the signals gives $\log F = -50$ there as well.
- The tolerance arm of D3 varies $\tau^2$ (0.5, 1.5, 4.5, 15).

**Estimator with evolvable noise.** Output nodes regulate nothing, so once the noise of all regulators is fixed, the output-node noises are independent and the fitness factorizes over output nodes. Each output node's own noise is integrated exactly by Gauss-Hermite quadrature (20 points); only the regulators' noise is sampled, $n$ draws per environment, and averaged in log space (log-sum-exp):

$$\hat F = \frac{1}{n}\sum_{m=1}^{n}\prod_g \phi_g\big(h_g^{(m)}\big), \qquad \phi_g(h) = \int \mathcal{N}\big(\eta;0,(\varsigma^{\eta}_g)^2\big)\,\exp\left(-\frac{\big(\log 2\sigma(h+\eta) - \theta_g\big)^2}{2\tau^2}\right)d\eta$$

- Draws: $n = 16$ per environment in training, fresh at every step; 256 for every logged value; 2,048 for the final value of a run.
- **Known limit.** When noise has evolved, the average is carried by the luckiest draws: the effective sample size, $(\sum_m u_m)^2/\sum_m u_m^2$ with $u_m = \prod_g\phi_g$, is about 1 of 2,048. The log of an average of few draws is biased low, so reported $\log F$ with noise is slightly too low (2,048 draws give 0.1 to 0.7 more than 256). Training with 64 draws instead of 16 raises gains by 0.6 to 0.8 and the number of noisy sensors by a third to a half, and changes no comparison (pilot log, "D3 check"). Directions and comparisons are reliable; absolute gains are underestimated by about 1.

## 7. Environments (module: Environments & experiments)

An environment is a vector of true signals $s$, the sensed signals $\tilde s$, and the optimum $\theta$.

**Teacher.** One per seed. Wiring and signs: the E. coli network (sparse wiring). Weight sizes: $|w_{ij}| = 0.5\,e^{0.4 z_{ij}}$ with $z_{ij}$ standard normal (median 0.5, log-standard deviation 0.4). Promoter biases: normal with standard deviation 0.5. Sensor weights: the curated signs, size 1; activity biases 0. The median 0.5 was chosen in a pilot: at 1.0 chains of repression drive some outputs to $-248$ and at 0.7 to $-50$; at 0.5 fewer than 0.03% of output values fall below $-5$ (lowest $-10$ to $-16$), and a typical output node varies over environments with standard deviation 0.17 to 0.20.

**Optimum.** $\theta = \hat x^{\text{teacher}}(s)$: the teacher's output for the *true* signals, without any noise.

**True signals.** The $d$ signals are assigned at random, once per seed, to groups of 5 (the last group has 3 in the full network). With $z_g$ one standard normal per group and $\varepsilon_k$ one per signal, all independent and redrawn for every environment,

$$s_k = \sqrt{c}\; z_{g(k)} + \sqrt{1-c}\;\varepsilon_k$$

so every signal has variance 1, two signals of the same group have correlation $c$, and signals of different groups are independent. The groups are random: they are not chosen to match the wiring. Signals are not normalized.

**Sensed signals.** $\tilde s_k = s_k + \nu_k\,\xi_k$ with $\nu_k = \alpha\, r_k$. The $r_k$ are drawn once per seed, log-uniform between 1/3 and 3, so some signals are always sensed more reliably than others; which ones is random, not engineered. $\xi_k$ is standard normal, redrawn for every environment and **shared by the whole population**: it is the environment's cue being wrong, not a difference between individuals. (Differences between individuals are the evolvable noise of D3.)

**What can be known in advance.** Given the sensed signals, the best estimate of a true signal and the variance that remains are exact for these Gaussian signals. Using signal $k$ alone: estimate $\tilde s_k/(1+\nu_k^2)$, remaining variance $\nu_k^2/(1+\nu_k^2)$. Using all sensed signals of the group (pooling): the posterior mean, with remaining variance equal to the diagonal of $P - P(P+N)^{-1}P$, where $P$ is the within-group correlation matrix (1 on the diagonal, $c$ elsewhere) and $N$ the diagonal matrix of the $\nu_k^2$. With $c = 0$ the two coincide. These define the references of section 9.

**Supply of environments.** D2 and D3: every training step draws 16 new environments; none is ever reused. Evaluation uses a fixed set of 256 environments, the same for every run of one (seed, $c$, $\alpha$), never used for training. D1: a fixed set of $K$ environments for training and 256 further ones for held-out evaluation, with $c = 0$ and $\alpha = 0$.

## 8. Training (module: Model core)

**Students.** Start: weights normal with standard deviation 0.05 on every allowed edge, promoter biases 0, sensor weights at the curated signs (size 1), activity biases 0. This is far from the teacher on purpose: a student that starts at the base network would already have the teacher's signs. All four parameter groups are trained; entries outside the mask stay zero; signs are free. **Shared start:** in the results the dense student starts from exactly the sparse student's start, with zero weight on every connection E. coli does not have, so that the two differ only in what they are allowed to change.

### Gradient descent in D2 and D3

- Adam (Kingma & Ba, ICLR 2015), float32, 4,000 steps, 16 fresh environments per step. Step size 0.01 (sparse) and 0.001 (dense), multiplied by a factor that falls from 1 to 0.1 over the run along a half cosine, to settle the mini-batch fluctuations.
- The dense step size is smaller because a dense node has about 100 times more incoming weights, so the same step per weight moves its input far more; an early pilot found the dense student unstable at larger step sizes. **Consequence:** learning *speed* cannot be compared between the wirings (section 10). End points can: both have levelled off by step 4,000.
- Biologically: a population meets a random sequence of environments, 16 per generation.
- **Evolvable noise (D3).** Each node has a promoter noise level and each sensing node a sensor noise level, trained as $\log\varsigma$ (multiplicative changes, stays positive), clipped to $[10^{-6}, 10]$, starting at 0.1. Step size 0.03 for both wirings. Noise is Gaussian, mean zero, added to $h$ or $u$ before the nonlinearity, independent between individuals and nodes.

### Gradient descent in D1

- Plain gradient descent (no momentum, no per-parameter rescaling: these have no SSWM counterpart), float64. Step size $0.005\,\tau^2$ (the gradient scales as $1/\tau^2$). Each step uses either all $K$ environments or 16 drawn at random from them.

### SSWM (D1 only)

- **Mutation.** One parameter, chosen uniformly among all mutable parameters (edge weights in the mask, sensor weights, both kinds of bias), changed by $\sigma_m \times$ a standard normal; $\sigma_m = 0.05$ unless varied (0.1 down to 0.003125). Additive, so signs can cross zero. For scale: the student's weights have a typical size of 0.05 to 0.08, so $\sigma_m = 0.05$ is a large mutation.
- **Step.** Draw 256 candidate mutations; of the beneficial ones, fix one with probability proportional to its gain in $\log F$ (Kimura's fixation probability, about twice the selection coefficient). No deleterious fixation. The gain is computed on all $K$ environments or on a random 16 of them, matching what gradient descent uses.
- **Why SSWM and gradient descent should agree on average.** For a mutation of size $\delta$ on a parameter with gradient $g$, the gain is about $g\delta$ and the fixation weight $\max(g\delta, 0)$, so the expected change per fixation is proportional to $g$: SSWM moves along the gradient on average (Lande, Evolution 1979). Differences come from one parameter changing at a time, finite steps and chance.

### Stopping in D1

Both methods stop when the training $\log F$ on all $K$ environments first exceeds a set level, so that networks are compared at equal training fitness. The level is $-0.3$ when each step uses all environments. When each step uses 16 of 96, SSWM at $\sigma_m = 0.05$ never reaches $-0.3$ (selection on a small subset keeps fixing mutations that fit the subset and hurt the rest); there the level is $-3.3$, which every such run reaches.

## 9. Experiments and measurements

### D1: SSWM against gradient descent

- **Runs** ($K = 96$). A *start* is the student's initial weights. A *repeat* keeps the start and the environments and changes only the random mutations (SSWM) or the order of mini-batches (gradient descent).
  - *Both methods on all 96 environments per step*, stopped at $-0.3$: three teachers (seeds 100, 200, 300); gradient descent from 3 to 5 starts per teacher; SSWM from the same starts plus repeats. Mutation sizes 0.1 to 0.003125 on teacher 100, starts 0 and 1.
  - *Both methods on a random 16 per step*, stopped at $-3.3$: teacher 100; 5 starts for gradient descent with repeats; SSWM from starts 0 and 1 with repeats, at five mutation sizes.
  - One long run per method from the same start, for the trajectories.
  - Earlier runs with $K = 24$ (the task is then memorized, not learned: $\log F$ on new environments $-6$ to $-17$) show the same dose-response.
- **Measured for every pair of final networks**, in six classes (gradient descent or SSWM, same or different start; between methods, same or different start), and for every network against its teacher:
  - weight correlation: Pearson correlation of the two weight matrices over all entries;
  - output difference: root-mean-square distance between the two networks' outputs on 256 new environments, in units of $\tau$ (equal to the difference per output node in units of $\tau_g$).
- **Dose-response.** The weight correlation of an SSWM run with the gradient descent run from the same start, against $\sigma_m$.

### D2: dense against sparse under noisy sensing

- **Runs.** 5 seeds (100 to 500). For each: $c \in \{0, 0.7\}$ with $\alpha \in \{0, 0.5, 1, 2\}$, and $c \in \{0.35, 0.9\}$ at $\alpha = 1$; both wirings; no evolvable noise. For seed 100 also *trajectories*: evaluation at closely spaced steps, with all runs of a condition on the same sequence of training environments.
- **Main measure.** $\log F$ of the dense student minus that of the sparse student, same seed and setting (both are evaluated on the same 256 environments). Reported as mean, standard deviation and range over seeds; the spread over seeds is mostly a spread of problems, so the comparison is always within a seed.
- **References, computed from the teacher alone** (no trained student): feed the teacher an estimate of the true signals and take $\log F$ of its output on 2,048 environments. *Single-signal reference*: each signal estimated from its own sensed value. *Pooled reference*: each signal estimated from all sensed signals of its group. Prediction: the sparse student follows the first, the dense student the second. These are benchmarks, not bounds: feeding a point estimate into a network with saturating nodes is not the best possible response, and students usually do somewhat better.
- **Mechanism check (pooling).** Write the student's response to one unit of sensed signal $j$ as a combination of the teacher's responses to the signals, with coefficients $B_{kj}$ (least squares; responses are measured as the change of output from the reference state). A student that feeds the teacher the estimate $\hat s = A\,\tilde s$ has $B = A$. Compare $B$ with the single-signal estimate (diagonal $1/(1+\nu_k^2)$) and the pooled one: the own-signal entries, the entries for other signals of the same group (the *pooling coefficient*), and those for other groups (expected zero).
- **Mechanism check (which connections).** Each connection the dense wiring adds is classified from the teacher's responses: *own* if source and target respond to a common signal, *pooling* if they respond to different signals of one group and to no common one (7.3% of the new connections), *other* otherwise. Then the pooling connections are set to zero in the trained student, and $\log F$ and the pooling coefficient are measured again; along the trajectories this is done at every evaluation.

### D3: evolvable noise

- **Runs.** Every D2 setting again with evolvable noise, both wirings. Tolerance arm: $\tau^2 \in \{0.5, 4.5, 15\}$ besides 1.5, sparse, $c = 0$, $\alpha = 1$, seeds 100 and 200. Trajectories for seed 100 as in D2, recording also the fitness with the noise switched off and the noise level of every regulator.
- **Main measures.** The gain; the evolved noise levels by kind (sensor, promoter of regulators, promoter of outputs); which sensing regulators carry sensor noise above 0.3 (true signals have standard deviation 1).
- **Controls stored with every noisy run.** $\log F$ with the evolved noise switched off (how much the network relies on its noise), and with outputs held at their noisy averages (separates the spread, which is hedging, from a shift of the mean).
- **Bet-hedging prediction.** Consider one direction of output space along which the mismatch between network and optimum varies over environments with variance $\lambda$ (Gaussian), and a population whose outputs are spread along it with variance $v$. The mean of $\log F$ along that direction is $-\tfrac12\ln(1+v/\tau^2) - \lambda/\big(2(\tau^2+v)\big)$. It is largest at $v = \max(0, \lambda - \tau^2)$: spread pays only where the unpredictable mismatch exceeds the tolerance (Bull, Evolution 1987). Summing the improvement over the directions $i$ with $\lambda_i > \tau^2$,

$$\text{predicted gain} = \sum_{i:\ \lambda_i > \tau^2}\left[\frac{\lambda_i}{2\tau^2} - \frac12 - \frac12\ln\frac{\lambda_i}{\tau^2}\right]$$

  The $\lambda_i$ are the eigenvalues of the covariance, over 2,048 environments, of the mismatch. Two versions: (a) from the teacher alone, the mismatch of the single-signal reference (for the sparse wiring) or the pooled reference (for the dense wiring); (b) from the trained noise-free student's own mismatch. Both have no fitted parameter.
- **Tests.** (1) Gain against prediction over all runs. (2) Gain against $\tau^2$: it must vanish when $\tau^2$ exceeds the largest $\lambda_i$. (3) Direction: for a student with evolved noise, the share of its output noise variance that lies in the directions with $\lambda_i > \tau^2$, and the variance along each against $\lambda_i - \tau^2$. (4) One gene: for an output gene with large evolved noise, the distribution over individuals of its expression relative to the optimum, in the environments where the sensor of its main signal reads too low or too high, sparse against dense. (5) Location: sensing regulators predicted to carry noise are those whose signals have unpredictable output variance above $\tau^2$ (the teacher's squared output change per unit of the signal times the signal's remaining variance, summed over the regulator's signals); compare with those that do.

### Logging

- D2 and D3: evaluation $\log F$ every 500 steps and at the end (with noise: also the effective sample size and median and maximum noise levels by kind). Per run, in `results/summaries/pilot_teacher_d23_<tag>.json`: this history, the final value, the $\nu_k$ and remaining variances, the response of the student to each signal, and for noisy runs all noise levels and the controls. Trained weights in `runs/pilot_teacher/<tag>/` (not committed) for runs made after 2026-11-26.
- D1: training and held-out $\log F$ every 2,000 fixations or 1,000 steps; final weights and held-out outputs in `runs/pilot_teacher/d1/` (not committed); pair values in `results/summaries/pilot_teacher_d1_pairs.json`.

## 10. Results

Figures: `results/figures/pres_*.png` (drawn by `scripts/make_pres_figures.py`). $\log F$ values are on 256 environments never used in training; ± is the standard deviation over the 5 seeds. Seeds differ in their teacher, so they differ in scale; comparisons are always within a seed.

### D1: the update rule matters only through the size of mutations

Weight correlation / output difference (in $\tau$) of two final networks, at SSWM mutation size 0.05:

| Kind of pair | Both on all 96 environments, at $\log F = -0.3$ (3 teachers) | Both on 16 of 96, at $-3.3$ (1 teacher) |
| --- | --- | --- |
| gradient descent, same start | 1.00 / 0 (no randomness) | 1.00 / 0.32 |
| gradient descent, different starts | 0.86 / 0.91 | 0.84 / 2.15 |
| SSWM and gradient descent, same start | 0.72 / 1.08 | 0.70 / 3.42 |
| SSWM and gradient descent, different starts | 0.66 / 1.12 | 0.67 / 3.48 |
| SSWM, same start | 0.62 / 1.04 | 0.62 / 3.46 |
| SSWM, different starts | 0.55 / 1.11 | 0.63 / 3.48 |
| gradient descent and its teacher | 0.73 / 1.16 | 0.69 / 3.23 |
| SSWM and its teacher | 0.56 / 1.14 | 0.61 / 3.13 |

- Gradient descent's endpoint is fixed by its start. SSWM's is not: two SSWM runs from one start differ from each other more than either differs from the gradient descent run.
- Both methods end equally far from the teacher's *outputs* on new environments, although gradient descent ends closer to the teacher's *weights*.

Weight correlation with the gradient descent run from the same start, against the SSWM mutation size $\sigma_m$ (teacher 100, starts 0 and 1):

| $\sigma_m$ | 0.1 | 0.05 | 0.025 | 0.0125 | 0.00625 | 0.003125 |
| --- | --- | --- | --- | --- | --- | --- |
| both on all 96 environments | 0.64 | 0.68 | 0.74 | 0.76 | 0.86 | 0.92 |
| both on 16 of 96 | not reached | 0.70 | 0.83 | 0.92 | 0.96 | 0.98 |
| two SSWM runs, same start (16 of 96) | | 0.62 | 0.74 | 0.87 | 0.92 | 0.96 |

- As mutations shrink, SSWM ends where gradient descent ends, and its excess total weight disappears (sum of absolute weights 2,134 at 0.05 against 563 at 0.003125 and 530 for gradient descent, in the mini-batch runs). With $K = 24$ the correlation reaches 0.98 as well.
- **Conclusion.** At large mutation size SSWM follows a noisy version of gradient descent's path; it is not a different search. Gradient descent is therefore used in D2 and D3 as the limit of small mutations.

### D2: a dense wiring does better because its new connections pool correlated signals

Dense minus sparse, final $\log F$:

| | $\alpha = 0$ | $\alpha = 0.5$ | $\alpha = 1$ | $\alpha = 2$ |
| --- | --- | --- | --- | --- |
| $c = 0$ | $-0.01 \pm 0.16$ | $-0.23 \pm 0.13$ | $-0.47 \pm 0.15$ | $-0.64 \pm 0.12$ |
| $c = 0.35$ | | | $+1.87 \pm 0.56$ | |
| $c = 0.7$ | $+0.02 \pm 0.13$ | $+3.85 \pm 0.80$ | $+7.79 \pm 1.73$ | $+7.77 \pm 2.28$ |
| $c = 0.9$ | | | $+13.44 \pm 2.88$ | |

- The dense student is ahead in every seed whenever $c > 0$ and $\alpha > 0$, and not otherwise. For scale, at $c = 0.7$, $\alpha = 1$ the sparse student ends at $-29.7$ and the dense one at $-21.9$.
- **Pooling, in function.** At $c = 0.7$ the dense student's response uses the other sensed signals of a group with coefficient 0.111, the best pooled estimate with 0.112, the sparse student with 0.006. With $c = 0$ the dense coefficient is 0.000.
- **Pooling, in the connections.** The pooling connections carry 8.5% of the new weight at $c = 0.7$ against 3.8% at $c = 0$, and 81% of the larger ones (above 0.02) have the sign pooling requires (49% at $c = 0$; chance is 50%). Setting them to zero takes the dense student from $-21.9$ to $-28.6$ at $c = 0.7$, close to the sparse student, and lowers the pooling coefficient to 0.030; at $c = 0$ it costs 0.6. Removing as many randomly chosen other new connections costs about 0.6 at either correlation, so that small cost is the general cost of deleting trained connections, not pooling. Pooling is spread over thousands of weak connections, not a few strong ones.
- The references behave as benchmarks, not bounds: the sparse student does better than the single-signal reference ($-29.7$ against $-33.6$), the dense student is within 0.6 of the pooled one.

### D3: noise is kept when sensing is unreliable, and the wiring that can pool gains less from it

Gain in $\log F$ from evolvable noise at $\alpha = 1$:

| $c$ | sparse | dense | dense / sparse, per seed |
| --- | --- | --- | --- |
| 0 | $10.6 \pm 3.2$ | $11.0 \pm 3.3$ | $1.04 \pm 0.03$ |
| 0.35 | $11.1 \pm 3.4$ | $10.5 \pm 3.2$ | $0.95 \pm 0.03$ |
| 0.7 | $11.4 \pm 3.8$ | $8.2 \pm 2.8$ | $0.72 \pm 0.05$ |
| 0.9 | $11.3 \pm 3.8$ | $5.7 \pm 2.1$ | $0.50 \pm 0.04$ |

- **H1.** With exact sensing no noise is kept: all gains are within 0.15 of zero, and the noise levels decay. With noisy sensing the simulated gain follows the prediction from the teacher alone: correlation 0.96 over 80 runs (5 seeds, 8 settings, 2 wirings), with no fitted parameter. The gain vanishes at loose tolerance: predicted / simulated 56 / 41, 12.3 / 10.9, 1.7 / 1.8, 0.03 / 0.02 at $\tau^2$ = 0.5, 1.5, 4.5, 15 (seed 100).
- **H2.** The dense student gains less the more it can pool; the ratio is the same in every seed.
- **Where the noise is.** In regulators only: no output gene keeps noise above 0.3. The sparse student ends with about 6 regulators with noisy sensing and 2 with noisy expression, the dense student with 6 to 10 and 13 to 16. Of the noise in the outputs, 93 to 98% lies in the few directions of output space where the optimum is least predictable.
- **What the dense student does differently** ($c = 0.9$, 5 seeds): among output genes with large noise, its mean expression is closer to the optimum in every gene, and its noise is smaller in 86 to 100% of them. At $c = 0.7$ (seed 100) its mean is closer in every gene but its noise is smaller in only half.
- **Removing pooling removes the difference:** with evolvable noise at $c = 0.7$, the dense student without its pooling connections ends at $-20.5$, the sparse student at $-20.1$, the dense student at $-14.6$ (seed 100).

### Checks

- **Third teacher for D1** (seed 300): the same ordering.
- **Group size** (2, 5, 10 signals per group; $c = 0.7$, $\alpha = 1$): dense minus sparse $+3.2 \pm 1.4$, $+7.7 \pm 1.8$, $+10.7 \pm 2.9$.
- **Training length** (12,000 steps instead of 4,000; seeds 100 and 200): the dense advantage and all gains from noise change by less than 0.6.
- **Noise draws** (64 instead of 16 in training, 2,048 instead of 256 in evaluation): raise the gains by about 1; they close 50 to 80% of the shortfall against the prediction at $\alpha = 2$ and at $\tau^2 = 0.5$.
- **Start of the dense student:** from its own random start instead of the shared one, its final $\log F$ differs by $0.1 \pm 0.15$.
- **A second seed for the trajectories** (200) shows the same pattern as seed 100.

### What must not be claimed

- **Differences in learning speed between the wirings.** In the trajectories the dense student lags the sparse one at intermediate steps. This is its smaller step size: a sparse student trained at the dense step size is slower than the dense one and has not converged after 4,000 steps.
- **Transient noise as a property of the dense wiring.** With exact sensing the dense student uses noise transiently while it is far from the optimum, and the sparse student does not. The sparse student at the dense step size does so even more. Transient noise appears in whichever network adapts slowly relative to its noise levels.
- **The references as limits.** They are not upper bounds (see D2).

### Limits

- Runs with exact sensing end at $\log F = -0.2$ to $-0.6$, not 0: 4,000 steps do not fully converge.
- Reported $\log F$ with noise is biased low by about 1 (section 6). A single $\log F$ on the 256 evaluation environments can differ by up to 2.9 from the value on 2,048 fresh ones; differences within a seed are unaffected.
- Which regulators become noisy is only partly predicted: in the sparse wiring 94% of the sensors that turned noisy were predicted, but only 47% of the predicted ones turned noisy.
- One teacher weight scale and one range of $r_k$; neither was varied. The mini-batch version of D1 has one teacher and compares networks at low fitness.
- The trajectories and the one-gene comparison are single-seed illustrations; the tables above are what the claims rest on.

## 11. Codebase and workflow

- **Tools.** WSL2 in Visual Studio Code, with Claude Code working directly in the repository. PyTorch. Runs so far were made on Robert's laptop (NVIDIA GTX 1660 Ti, 8 logical cores, 7.7 GB of memory). One GPU job at a time fits in memory (about 4 GB each); two CPU jobs can run beside it and slow it by about 1.3 times.
- **Measured run times** on that machine: D2 run 2 minutes; D3 run 6.6 minutes (20 minutes with 64 noise draws); D1 gradient descent 2 to 17 minutes; D1 SSWM 13 minutes ($K = 24$) to 45 minutes ($K = 96$). The complete grid of section 9 (180 runs, plus the tolerance arm and the 64-draw check) took about 14 hours with CPU jobs beside it; the 28 D1 runs of the second night took about 5.5 hours on two CPU streams.
- **Every function and non-obvious line is commented**, since the code will be turned in.
- **Who does what.** Planned: Robert D1, all results figures and shared code; Sam D2; Mateja D3. The runs and analysis reported here were made on Robert's machine.
- **How to reproduce.** From the repository root, with the virtual environment active:

```
python scripts/pilot_teacher.py d23 --tag e --seed 300 --steps 4000 --noise_lr 0.03 --c 0.0 0.7 --alpha 1.0          # D2 and D3 runs
python scripts/pilot_teacher.py d1 --tag x_sswm96 --method sswm --K 96 --steps 400000 --target -0.3 --inits 0 1 2   # D1 runs
python scripts/pilot_grid_summary.py; python scripts/pilot_theory.py; python scripts/pilot_mechanism.py; python scripts/pilot_d1_pairs.py
python scripts/make_pilot_figures.py
# presentation figures: summaries first, then the figures
python scripts/pilot_d1_talk.py; python scripts/pilot_shared_start.py; python scripts/pilot_gene_panel.py; python scripts/pilot_pooling_edges.py
python scripts/make_pres_figures.py; python scripts/make_viewer_video.py
```

  Tags (a run already present in a tag's file is skipped): `c` to `g` = seeds 100 to 500, main grid (sparse students used in the results); `c2` to `g2` = the dense students from the shared start; `tj100`, `tj200`, `tjp100` = trajectories (`tjp100` with the pooling ablation recorded); `t<seed>_<tau2>` = tolerance arm; `m<seed>` = core setting with saved weights; `grp*`, `L*`, `s64*`, `slow100` = checks; D1: `x_*`, `y_*`, `z_*` = teachers 100, 200, 300, `ms96_*` = mutation sizes, `bx*` and `gdall*` = all environments per step, `lv33_*` = 16 per step stopped at $-3.3$, `tr_*` = long runs.
- **Random streams** in `scripts/pilot_teacher.py`, all set by one `--seed`: teacher, signal groups and $r_k$ = seed; environment draws = seed + 1; training noise = seed + 4; student start = seed + 10 (+ start index in D1); the evaluation set is a fixed stream.
- **Data that cannot go in git.** Raw runs and trained weights go in a local `runs/` folder (git-ignored). Finished runs are copied to the shared OneDrive folder (from WSL it is under `/mnt/c/Users/<you>/OneDrive - <University>/`), in `grn-nn-runs/{D1,D2,D3}/`; only the owner of a D-folder writes to it, and a copied run is never edited. Never run simulations inside the OneDrive folder (slow, and sync conflicts with files still being written). Small summaries (JSON) and figures go in `results/` and are committed.
- **GitHub repository** holds everything needed to reproduce and understand the results, but not bulky outputs: source code, tests, the processed network file, docs (this file, `docs/DECISIONS.md`, `docs/PILOT_LOG.md`, `CLAUDE.md`), small result summaries and figures. Work on a branch per module or task; Robert may merge directly while working alone, pull requests with one reviewer once collaborators join; a test for each interface.
- **CLAUDE.md** at the repository root holds the conventions (units, array shapes, signs, seeding, how to run tests). Claude Code reads it at the start of every session.

```
grn-nn/
  CLAUDE.md, README.md
  docs/            SPEC.md (this file), DECISIONS.md, PILOT_LOG.md, PILOT_LOG_v1.md (pilots of the earlier design), CURATION.md
  data/raw/        RegulonDB files of the version used
  data/curated/    sensor table
  data/processed/  network files produced by the data module (full network, and d1/ for the D1 network)
  src/grnnn/       network.py, model.py, fitness.py, train_gd.py, sswm.py (envs.py, metrics.py, runs.py: earlier design, not used by the results)
  scripts/         pilot_teacher.py (all training runs), pilot_*.py (analysis), make_pres_figures.py (presentation figures),
                   make_pilot_figures.py, make_talk_figures.py, make_network_figure.py, make_viewer.py, make_viewer_video.py
  tests/
  results/         summaries/, figures/, viewer/ (committed)
  runs/            raw outputs and trained weights (git-ignored)
```

| Module | Contents | Owner |
| --- | --- | --- |
| Data & network | RegulonDB parsing, signal pruning, acyclic ordering, sensor map, scaled-down D1 network | Robert |
| Model core | forward pass, nonlinearity, noise, fitness estimators, gradient descent trainer, SSWM engine | Robert first, then shared |
| Environments | teacher, signals, sensing noise (now in `scripts/pilot_teacher.py`) | Robert |
| Experiments | D1 and figures: Robert; D2: Sam; D3: Mateja | see above |
