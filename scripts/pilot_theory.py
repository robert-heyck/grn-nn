"""References and bet-hedging predictions for the D2/D3 pilot grid, from the teacher and the signal statistics alone.

For each seed and (c, alpha): feed the teacher an estimate of the true signals made from the sensed ones, and measure the
mismatch to the optimum. Estimates: 'trust' (sensed signal as is), 'shrink' (each signal scaled by 1/(1+sigma_k^2): the best
use of one signal alone), 'pool' (posterior mean given all sensed signals of the group). The mismatch covariance has
eigenvalues lambda_i; bet-hedging theory (Gaussian mismatch, freely shaped Gaussian phenotype noise) gives the best noise
variance max(0, lambda_i - tau^2) per direction and the gain sum_i [lambda_i/(2 tau^2) - 1/2 - 1/2 ln(lambda_i/tau^2)].
"""
import json, math, os, sys, warnings, numpy as np, torch
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
sys.path.insert(0, "scripts")
import pilot_teacher as P
from grnnn.model import forward, make_structure
from grnnn.network import load_network
from scipy.stats import spearmanr
net = load_network("data/processed"); st = make_structure(net, 2, dtype=torch.float64)
sens = (net["sensor_sign"][:st.n_reg] != 0); has = sens.any(1); nodes = net["nodes"]["name"].tolist(); signames = net["signals"]["name"].tolist()
TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}
N = 2048
def hedge(lam, t2):
    lam = lam[lam > t2]
    return float((lam / (2 * t2) - 0.5 - 0.5 * np.log(lam / t2)).sum()), int(len(lam))
def analyse(seed, c, alpha, t2=1.5):
    teacher = P.make_teacher(st, seed, 0.5)
    env = P.Environments(st.n_signals, c, alpha, seed, "cpu", torch.float64)
    L2 = P.unit_lengths(teacher, st, env)  # squared output change per unit of each signal (d,)
    s, sensed = env.draw(N)
    a = 1 / (1 + env.sigma ** 2)
    pool = torch.zeros_like(s)
    for g in range(int(env.group.max()) + 1):
        i = torch.nonzero(env.group == g)[:, 0]
        prior = c * torch.ones(len(i), len(i), dtype=torch.float64) + (1 - c) * torch.eye(len(i), dtype=torch.float64)
        pool[:, i] = sensed[:, i] @ torch.linalg.solve(prior + torch.diag(env.sigma[i] ** 2), prior)
    out = {"sigma": env.sigma.tolist(), "L2": L2.tolist()}
    with torch.no_grad():
        th = forward(teacher, st, s)
        out["ignore"] = float(-((th - th.mean(0)) ** 2).sum(1).mean() / (2 * t2))
        for name, est in (("trust", sensed), ("shrink", sensed * a), ("pool", pool)):
            D = forward(teacher, st, est) - th  # mismatch (N, G)
            lam = np.linalg.svd(((D - D.mean(0)) / math.sqrt(N)).numpy(), compute_uv=False) ** 2
            gain, n_dir = hedge(lam, t2)
            out[name] = {"logF": float(-(D ** 2).sum(1).mean() / (2 * t2)), "gain": gain, "n_dir": n_dir, "top": lam[:6].round(2).tolist(),
                         "bias": float((D.mean(0) ** 2).sum() / (2 * t2))}
    # per-signal unpredictable output variance (single-signal use), and its sum over the signals each regulator senses
    V = (L2 * env.sigma ** 2 * a).numpy()
    out["V_signal"] = V.tolist(); out["V_reg"] = (sens * V[None, :]).sum(1).tolist()
    return out
res = {}
def sim(seed, tag=None):
    f = f"results/summaries/pilot_teacher_d23_{tag or TAGS[seed]}.json"
    return json.load(open(f)) if os.path.exists(f) else {}
print("References (teacher fed an estimate of the signals) against simulations; all log F, tau^2 = 1.5")
print(f"{'seed':>4} {'c':>4} {'alpha':>5} | {'ignore':>7} {'trust':>7} {'shrink':>7} {'pool':>7} | {'sim sparse':>10} {'sim dense':>9} | hedging gain predicted (directions): shrink, pool | sim gain sparse, dense")
rows = []
for c in (0.0, 0.35, 0.7, 0.9):
    for alpha in (0.5, 1.0, 2.0):
        for seed in TAGS:
            d = sim(seed); g = lambda w, n: d.get(f"{w}|c{c}|a{alpha}|noise{n}", {}).get("final")
            if g("sparse", 0) is None: continue
            o = analyse(seed, c, alpha); res[f"{seed}|{c}|{alpha}"] = o
            gs = None if g("sparse", 1) is None else g("sparse", 1) - g("sparse", 0); gd = None if g("dense", 1) is None else g("dense", 1) - g("dense", 0)
            f = lambda x: "    -" if x is None else f"{x:6.2f}"
            print(f"{seed:4} {c:4} {alpha:5} | {o['ignore']:7.2f} {o['trust']['logF']:7.2f} {o['shrink']['logF']:7.2f} {o['pool']['logF']:7.2f} | {g('sparse',0):10.2f} {f(g('dense',0)):>9} | {o['shrink']['gain']:6.2f} ({o['shrink']['n_dir']}), {o['pool']['gain']:6.2f} ({o['pool']['n_dir']}) | {f(gs)}, {f(gd)}", flush=True)
            rows.append(dict(seed=seed, c=c, alpha=alpha, sparse=g("sparse", 0), dense=g("dense", 0), gain_sparse=gs, gain_dense=gd, shrink=o["shrink"]["logF"], pool=o["pool"]["logF"],
                             pred_shrink=o["shrink"]["gain"], pred_pool=o["pool"]["gain"]))
            for w in ("sparse", "dense"):
                r1 = d.get(f"{w}|c{c}|a{alpha}|noise1")
                if r1 is None: continue
                z = np.array(r1["sensor_noise"]); vr = np.array(o["V_reg"]); obs, pred = (z > 0.3) & has, (vr > 1.5) & has
                rows[-1][f"cls_{w}"] = [int(obs.sum()), int(pred.sum()), int((obs & pred).sum()), float(spearmanr(vr[has], z[has]).statistic)]
print("\nWhich sensors turn noisy: predicted = unpredictable output variance of the regulator's signals above tau^2")
print("  (observed noisy, predicted, both; rho = Spearman of evolved sensor noise with that variance, over 130 sensing regulators)")
for r in rows:
    if "cls_sparse" in r: print(f"  seed {r['seed']} c {r['c']} alpha {r['alpha']}: sparse {r['cls_sparse'][:3]} rho {r['cls_sparse'][3]:+.2f}" + (f" | dense {r['cls_dense'][:3]} rho {r['cls_dense'][3]:+.2f}" if "cls_dense" in r else ""))
# tolerance arm
print("\nTolerance arm (sparse, c 0, alpha 1): predicted hedging gain and directions against tau^2")
for seed in (100, 200):
    for t2 in (0.5, 1.5, 4.5, 15.0):
        d = sim(seed) if t2 == 1.5 else sim(seed, f"t{seed}_{t2}")
        r0, r1 = d.get("sparse|c0.0|a1.0|noise0"), d.get("sparse|c0.0|a1.0|noise1")
        if not r0 or not r1: continue
        o = analyse(seed, 0.0, 1.0, t2); z = np.array(r1["sensor_noise"]); vr = np.array(o["V_reg"])
        print(f"  seed {seed} tau^2 {t2:4}: shrink reference {o['shrink']['logF']:7.2f} sim {r0['final']:7.2f} | predicted gain {o['shrink']['gain']:6.2f} ({o['shrink']['n_dir']} directions) sim gain {r1['final']-r0['final']:6.2f} | sensors predicted {(vr[has] > t2).sum()} observed noisy {(z[has] > 0.3).sum()}")
        rows.append(dict(seed=seed, tau2=t2, sparse=r0["final"], gain_sparse=r1["final"] - r0["final"], shrink=o["shrink"]["logF"], pred_shrink=o["shrink"]["gain"], n_pred=int((vr[has] > t2).sum()), n_obs=int((z[has] > 0.3).sum())))
json.dump({"rows": rows, "detail": res}, open("results/summaries/pilot_teacher_theory.json", "w"))
