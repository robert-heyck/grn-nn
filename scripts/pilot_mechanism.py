"""Mechanism checks on the saved core-condition students (tags m<seed>; see docs/PILOT_LOG.md). Run from the repository root.

1. Pooling (D2): write each student's response to one unit of sensed signal j as a combination of the teacher's responses,
   sum_k B[k, j] * (teacher response to signal k). A student that feeds the teacher an estimate s_hat = A s_sensed has
   B = A. Compare B with the best single-signal estimator (diagonal 1/(1+sigma_k^2)) and the pooled one (posterior mean).
2. Bet-hedging from the student's own mismatch (D3): eigenvalues lambda_i of the covariance of (student - optimum) over
   fresh environments give the predicted gain sum_{lambda_i > tau^2} [lambda_i/(2 tau^2) - 1/2 - 1/2 ln(lambda_i/tau^2)].
3. Direction of the evolved noise (D3): variance of a noisy student's outputs along those eigen-directions, against the
   predicted lambda_i - tau^2.
Writes results/summaries/pilot_teacher_mechanism.json.
"""
import json, math, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
sys.path.insert(0, "scripts")
import pilot_teacher as P
from grnnn.fitness import sigmas
from grnnn.model import forward, make_structure, output_inputs, outputs, regulators_forward
from grnnn.network import load_network

T2, N = 1.5, 2048
TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}
net = load_network("data/processed")
ST = {"sparse": make_structure(net, 2, dtype=torch.float64), "dense": make_structure(net, 3, dtype=torch.float64)}
load = lambda f: json.load(open(f)) if os.path.exists(f) else {}
def params(seed, key):
    f = f"runs/pilot_teacher/m{seed}/{key.replace('|', '_')}.pt"
    return {k: v.double() for k, v in torch.load(f, weights_only=True).items()} if os.path.exists(f) else None
def hedge(lam):
    lam = lam[lam > T2]
    return float((lam / (2 * T2) - 0.5 - 0.5 * np.log(lam / T2)).sum()), int(len(lam))
out = []
for seed in TAGS:
    M, main = load(f"results/summaries/pilot_teacher_d23_m{seed}.json"), load(f"results/summaries/pilot_teacher_d23_{TAGS[seed]}.json")
    if not M: continue
    teacher = P.make_teacher(ST["sparse"], seed, 0.5)
    d = ST["sparse"].n_signals
    with torch.no_grad():
        Jt = forward(teacher, ST["sparse"], torch.eye(d, dtype=torch.float64)) - forward(teacher, ST["sparse"], torch.zeros(1, d, dtype=torch.float64))
    G = (Jt @ Jt.T).numpy()  # overlaps of the teacher's unit responses (d, d)
    for c in (0.0, 0.7):
        env = P.Environments(d, c, 1.0, seed, "cpu", torch.float64)
        s, sensed = env.draw(N)
        grp, sig = env.group.numpy(), env.sigma.numpy()
        A = np.zeros((d, d))  # pooled estimator: s_hat_k = sum_j A[k, j] sensed_j
        for g in range(grp.max() + 1):
            i = np.nonzero(grp == g)[0]
            prior = c * np.ones((len(i), len(i))) + (1 - c) * np.eye(len(i))
            A[np.ix_(i, i)] = np.linalg.solve(prior + np.diag(sig[i] ** 2), prior).T
        same = (grp[:, None] == grp[None, :]) & ~np.eye(d, dtype=bool)
        other = grp[:, None] != grp[None, :]
        with torch.no_grad():
            th = forward(teacher, ST["sparse"], s)
        for w in ("sparse", "dense"):
            key = f"{w}|c{c}|a1.0|noise0"
            if key not in M: continue
            row = {"seed": seed, "c": c, "wiring": w, "final": M[key]["final"], "final_main": main.get(key, {}).get("final")}
            R = np.array(M[key]["cross_response"])
            B = np.linalg.solve(G + 1e-6 * np.trace(G) / d * np.eye(d), R * np.diag(G)[:, None])
            row.update(B_diag=float(np.diag(B).mean()), shrink_diag=float((1 / (1 + sig ** 2)).mean()), pool_diag=float(np.diag(A).mean()),
                       B_same=float(B[same].mean()), pool_same=float(A[same].mean()), B_other=float(B[other].mean()),
                       corr_same=float(np.corrcoef(B[same], A[same])[0, 1]) if c > 0 else None,
                       corr_diag_shrink=float(np.corrcoef(np.diag(B), 1 / (1 + sig ** 2))[0, 1]), corr_diag_pool=float(np.corrcoef(np.diag(B), np.diag(A))[0, 1]))
            p = params(seed, key)
            if p is not None:
                with torch.no_grad():
                    D = (forward(p, ST[w], sensed) - th).numpy()
                lam = np.linalg.svd((D - D.mean(0)) / math.sqrt(N), compute_uv=False) ** 2
                row["logF_check"] = float(-(D ** 2).sum(1).mean() / (2 * T2))
                row["pred_gain"], row["n_dir"] = hedge(lam)
                row["top_lambda"] = lam[:8].round(2).tolist()
                n1 = main.get(f"{w}|c{c}|a1.0|noise1")
                row["sim_gain"] = None if n1 is None or row["final_main"] is None else n1["final"] - row["final_main"]
            # evolved noise of the noisy student of the same tag, along its own mismatch directions
            k1 = f"{w}|c{c}|a1.0|noise1"
            q = params(seed, k1)
            if q is not None and k1 in M:
                st = ST[w]
                with torch.no_grad():
                    D = (forward(q, st, sensed) - th).numpy()  # mismatch with the noise switched off
                    U, sv, Vt = np.linalg.svd((D - D.mean(0)) / math.sqrt(N), full_matrices=False)
                    lam, K, S = sv ** 2, 32, 256
                    g = torch.Generator().manual_seed(0)
                    z = [torch.randn(K, S, st.n_reg, generator=g, dtype=torch.float64) for _ in range(2)]
                    x = regulators_forward(q, st, sensed[:K], sigmas(q["u_eta"][:st.n_reg]) * z[0], sigmas(q["u_zeta"]) * z[1])
                    y = outputs(output_inputs(q, st, x))  # (K, S, G) outputs of S noisy individuals in each of K environments
                    dev = (y - y.mean(1, keepdim=True)).reshape(K * S, -1).numpy()
                proj = dev @ Vt[:12].T  # deviations along the 12 largest mismatch directions
                total = float((dev ** 2).sum(1).mean()) + float((sigmas(q["u_eta"][st.n_reg:]) ** 2).sum())
                n_dir = int((lam > T2).sum())
                row["noise"] = {"lambda": lam[:12].round(2).tolist(), "predicted": np.maximum(lam[:12] - T2, 0).round(2).tolist(), "evolved": proj.var(0).round(2).tolist(),
                                "total_noise_var": total, "share_in_predicted": float(((dev @ Vt[:n_dir].T) ** 2).sum(1).mean() / total), "n_dir": n_dir,
                                "gain": M[k1]["final"] - M[key]["final"]}
            out.append(row)
json.dump(out, open("results/summaries/pilot_teacher_mechanism.json", "w"))
f = lambda x: "   -  " if x is None else f"{x:6.2f}"
print("1. Pooling. B = student's use of each sensed signal, in units of the teacher's responses (mean over signals or pairs)")
print("   seed  c    wiring | own signal: student, single-signal best, pooled best | same-group other signal: student, pooled best (corr over pairs) | other groups: student")
for r in out:
    print(f"   {r['seed']} {r['c']:3} {r['wiring']:6} | {r['B_diag']:5.2f} {r['shrink_diag']:5.2f} {r['pool_diag']:5.2f} | {r['B_same']:6.3f} {r['pool_same']:6.3f} ({f(r['corr_same'])}) | {r['B_other']:7.4f} | corr of own-signal use with single-signal best {r['corr_diag_shrink']:.2f}, with pooled best {r['corr_diag_pool']:.2f}")
print("\n2. Bet-hedging gain predicted from the noise-free student's own mismatch, against the simulated gain (main grid)")
for r in out:
    if "pred_gain" in r: print(f"   {r['seed']} {r['c']:3} {r['wiring']:6} | log F here {r['final']:7.2f}, main grid {f(r['final_main'])}, recomputed {r['logF_check']:7.2f} | predicted {r['pred_gain']:6.2f} ({r['n_dir']} directions) simulated {f(r['sim_gain'])} | largest lambda {r['top_lambda'][:5]}")
print("\n3. Evolved noise along the student's own mismatch directions (variance; predicted = lambda - tau^2)")
for r in out:
    if "noise" in r:
        n = r["noise"]; print(f"   {r['seed']} {r['c']:3} {r['wiring']:6} gain {n['gain']:5.2f} | share of all noise variance inside the {n['n_dir']} predicted directions: {n['share_in_predicted']:.2f} (total {n['total_noise_var']:.1f})\n       lambda    {n['lambda'][:10]}\n       predicted {n['predicted'][:10]}\n       evolved   {n['evolved'][:10]}")
