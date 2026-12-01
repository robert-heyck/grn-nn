# Decision log

One line per decision: date, decision (and reason where useful). Entries are never deleted; a later entry supersedes an earlier one. Keep in sync with docs/SPEC.md.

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
| 2026-11-26 | Proposed version 2 of the spec written as docs/SPEC_v2.md (teacher network defines the optimum; signals sensed with noise, optionally correlated in groups; D2 = dense against sparse; D3 = the same with evolvable noise; D1 unchanged in question; capacity, mode 1 and D4 dropped), after pilots of all three deliverables (docs/PILOT_LOG.md). Version 1 is kept and stays in force until Robert has reviewed the results; open choices are listed in SPEC_v2 section 10 (Robert) |
| 2026-11-30 | Version 2 of the spec (teacher design) confirmed and made `docs/SPEC.md`; version 1, its scripts, configs, result files and raw runs removed from the repository (in git history up to `096267c`; its pilot log kept as `docs/PILOT_LOG_v1.md`). Reason: the results of D1 to D3 are complete under the teacher design. D4 is dropped as a deliverable. D1 is reported as a dose-response in the SSWM mutation size, with both methods on the same number of environments per step (Robert) |
