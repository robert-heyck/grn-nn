"""One output gene under the evolved noise, sparse against dense (D3 presentation panel; see docs/PILOT_LOG.md).

Networks trained with evolvable noise at alpha = 1 and correlation C. For each wiring and each of 256 evaluation
environments, S noisy individuals ("cells") give the log expression of every output gene; subtracting the optimum (the
teacher's value with the true signals) gives each cell's distance from the optimum.
1. Figure data (seed 100, tag tj100: both wirings from the same start and on the same environments), for two genes: the
   output gene with the largest noise in the sparse network, and one driven by another signal (SECOND). A gene's main
   signal is the signal with the largest teacher response. Environments are grouped by the sensing error of that signal
   (sensed minus true value): the N_ENV with the lowest ("sensor reads too low") and the N_ENV with the highest ("too
   high"). For each group and wiring: histogram of the cells' distance from the optimum, mean, share of cells within tau.
2. How typical is this (seeds 100 to 500; sparse from tags c..g, dense from c2..g2): among the output genes whose noise in
   the sparse network exceeds 0.5, the share in which the dense network has the smaller error of the mean and the smaller
   noise, and the medians.
Reads saved networks in runs/pilot_teacher/ (not committed). Writes results/summaries/pilot_teacher_gene_panel.json.
Run from the repository root.
"""
import json, math, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
import pilot_teacher as P
from grnnn.fitness import sigmas
from grnnn.model import forward, make_structure, output_inputs, outputs, regulators_forward
from grnnn.network import load_network

C, ALPHA, T2, K, S, N_ENV = 0.9, 1.0, 1.5, 256, 256, 40
TAU = math.sqrt(T2)
SECOND = "pdxA"  # second gene of the figure (see below for how it was chosen)
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = load_network("data/processed")
ST = {"sparse": make_structure(net, 2, device=dev), "dense": make_structure(net, 3, device=dev)}
R, d = ST["sparse"].n_reg, ST["sparse"].n_signals
genes, signals = net["nodes"]["name"].tolist()[R:], net["signals"]["name"].tolist()


def cells(seed, paths):
    """Distance of every cell from the optimum for both wirings, and what is needed to group the environments.

    Args: paths: {wiring: file of the trained network}. Returns: ({wiring: array (K, S, G)}, sensing error (K, d),
        teacher response per unit signal (d, G), sensing error s.d. of each signal (d,)).
    """
    teacher = P.make_teacher(ST["sparse"], seed, 0.5)
    env = P.Environments(d, C, ALPHA, seed, dev, torch.float32)
    ev = P.Environments(env.d, env.c, 0.0, 0, **env.kw); ev.group, ev.r, ev.sigma = env.group, env.r, env.sigma
    ev.gen = torch.Generator(device=dev).manual_seed(999)  # the evaluation set of the training runs
    s, sensed = ev.draw(K)
    X = {}
    with torch.no_grad():
        theta = forward(teacher, ST["sparse"], s)
        Jt = forward(teacher, ST["sparse"], torch.eye(d, device=dev)) - forward(teacher, ST["sparse"], torch.zeros(1, d, device=dev))
        for w, f in paths.items():
            p = {k: v.to(dev) for k, v in torch.load(f, weights_only=True).items()}
            g, parts = torch.Generator(device=dev).manual_seed(1), []
            for a in range(0, K, 8):  # a few environments at a time, to bound memory
                b = slice(a, a + 8)
                ze, zz = (torch.randn(8, S, R, generator=g, device=dev) for _ in range(2))
                x = regulators_forward(p, ST[w], sensed[b], sigmas(p["u_eta"][:R]) * ze, sigmas(p["u_zeta"]) * zz)
                h = output_inputs(p, ST[w], x)
                h = h + sigmas(p["u_eta"][R:]) * torch.randn(h.shape, generator=g, device=dev)  # promoter noise of the outputs (negligible)
                parts.append((outputs(h) - theta[b][:, None]).cpu())
            X[w] = torch.cat(parts).numpy()
    return X, (sensed - s).cpu().numpy(), Jt.cpu().numpy(), env.sigma.cpu().numpy()


def gene_stats(x):
    """x (K, S): [error of the mean (rms over environments), spread of cells within an environment, share within tau]."""
    return [float(np.sqrt((x.mean(1) ** 2).mean())), float(np.sqrt(x.var(1).mean())), float((np.abs(x) < TAU).mean())]


out = {"c": C, "alpha": ALPHA, "tau": TAU, "n_env": N_ENV, "genes": []}

# ---- 1. the figure: seed 100, both wirings from the same start
X, err, Jt, sig = cells(100, {w: f"runs/pilot_teacher/tj100/{w}_c{C}_a{ALPHA}_noise1.pt" for w in ST})
noise = {w: np.sqrt(X[w].var(1).mean(0)) for w in ST}
main = np.argmax(np.abs(Jt), 0)                   # main signal of every gene: the largest teacher response
first = int(np.argmax(noise["sparse"]))           # gene 1: the largest noise in the sparse network
# gene 2: a gene driven by another signal. Among the noisy genes whose main signal is not gene 1's, the two noisiest
# (rseB/rseC, glnS) have a smaller error of the mean in the dense network but about the same noise; pdxA, the third, shows
# both effects, as 25 of the 29 noisy genes of this network do, and is taken as the typical case.
for gi in (first, genes.index(SECOND)):
    ki = int(main[gi])
    order = np.argsort(err[:, ki])
    groups = {"low": order[:N_ENV], "high": order[-N_ENV:]}  # environments where the sensor of the main signal reads lowest / highest
    half = float(np.ceil(3.2 * max(noise["sparse"][gi], 1.0)))
    edges = np.linspace(-half, half, 49)
    g = {"gene": genes[gi], "signal": signals[ki], "signal_sigma": float(sig[ki]), "signal_response": float(Jt[ki, gi]), "edges": edges.tolist(),
         "all": {w: gene_stats(X[w][:, :, gi]) for w in ST}, "groups": {}}
    print(f"gene {genes[gi]}; main signal {signals[ki]} (teacher response {Jt[ki, gi]:+.2f} per unit, sensing error s.d. {sig[ki]:.2f})")
    print(f"  all {K} environments: " + "; ".join(f"{w}: error of the mean {v[0]:.2f}, spread of cells {v[1]:.2f}, within tau {v[2]:.0%}" for w, v in g["all"].items()))
    for name, idx in groups.items():
        g["groups"][name] = {"sensing_error": float(err[idx, ki].mean())}
        for w in ST:
            v = X[w][idx][:, :, gi]
            g["groups"][name][w] = {"hist": np.histogram(v, bins=edges, density=True)[0].tolist(), "mean": float(v.mean()), "within": float((np.abs(v) < TAU).mean()),
                                    "spread": float(np.sqrt(v.var(1).mean())), "sd_pooled": float(v.std())}
            print(f"  sensor reads too {name} (mean sensing error {err[idx, ki].mean():+.2f}), {w}: mean {v.mean():+.2f}, spread of cells {np.sqrt(v.var(1).mean()):.2f}, s.d. of the pooled histogram {v.std():.2f}, within tau {(np.abs(v) < TAU).mean():.0%}")
    out["genes"].append(g)

# ---- 2. how typical: five seeds
out["seeds"] = []
print("\nAmong the output genes with noise above 0.5 in the sparse network (error of the mean and noise in log expression):")
for seed, tag in {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}.items():
    paths = {"sparse": f"runs/pilot_teacher/{tag}/sparse_c{C}_a{ALPHA}_noise1.pt", "dense": f"runs/pilot_teacher/{tag}2/dense_c{C}_a{ALPHA}_noise1.pt"}
    if not all(os.path.exists(f) for f in paths.values()):
        continue
    X, _, _, _ = cells(seed, paths)
    miss = {w: np.sqrt((X[w].mean(1) ** 2).mean(0)) for w in ST}
    noise = {w: np.sqrt(X[w].var(1).mean(0)) for w in ST}
    sel = noise["sparse"] > 0.5
    top = int(np.argmax(noise["sparse"]))
    row = {"seed": seed, "n": int(sel.sum()), "lower_error": float((miss["dense"][sel] < miss["sparse"][sel]).mean()), "lower_noise": float((noise["dense"][sel] < noise["sparse"][sel]).mean()),
           "median_error": [float(np.median(miss[w][sel])) for w in ST], "median_noise": [float(np.median(noise[w][sel])) for w in ST],
           "top_gene": genes[top], "top": {w: gene_stats(X[w][:, :, top]) for w in ST}}
    out["seeds"].append(row)
    print(f"  seed {seed}: {row['n']:3d} genes; dense has the smaller error of the mean in {row['lower_error']:.0%}, the smaller noise in {row['lower_noise']:.0%}; medians sparse/dense: error "
          f"{row['median_error'][0]:.2f}/{row['median_error'][1]:.2f}, noise {row['median_noise'][0]:.2f}/{row['median_noise'][1]:.2f}; noisiest gene {row['top_gene']}: "
          + "; ".join(f"{w} error {v[0]:.2f}, noise {v[1]:.2f}, within {v[2]:.0%}" for w, v in row["top"].items()))
json.dump(out, open("results/summaries/pilot_teacher_gene_panel.json", "w"))
