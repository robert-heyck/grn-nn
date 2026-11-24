"""Pilot 15: can noise be made useful by larger targets, larger starting noise and faster noise?

Full network, mode 2, K = 4 (below capacity) and 16 (above), Adam at 0.01, one seed. delta/tau is at
most 19 so that the starting log F is not below about -100. Run from the repo root.
Stage 1: gain of a little noise per node at the start and end of noise-free training.
Stage 2: training with evolvable noise (starting level sigma0, relative rate rho) against the
noise-free run. Every regulator's noise is saved every 10 steps. Finished runs are skipped, so the
script can be restarted. Evaluation uses 256 draws (spec: 1024) to save time.
Output: runs/pilot15/*.npz (not in git) and results/summaries/pilots/pilot15.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
import pilots as P
from grnnn import fitness, model, train_gd

RAW = Path("runs/pilot15")
RAW.mkdir(parents=True, exist_ok=True)
STEPS, LR, EVERY = 2000, 1e-2, 10
out = P.OUT / "pilot15.json"
res = json.loads(out.read_text()) if out.exists() else {"stage1": [], "stage2": []}


def save():
    """Write the summary."""
    out.write_text(json.dumps(res, indent=1) + "\n")


def clean(K, dt, g):
    """Noise-free run of a setting: log F every EVERY steps, and gains at start and end."""
    f = RAW / f"clean_K{K}_dt{dt}_g{g}.npz"
    if f.exists():
        return np.load(f)
    st, p, s, th, tau, info = P.setup("full", 2, K, dt=dt, gamma=g)
    t = time.time()
    g0 = fitness.noise_gains(p, st, s, th, tau)
    q, log = train_gd.train(p, st, s, th, tau, LR, 2, 0, max_steps=STEPS, stop_rule=False, optimizer="adam")
    g1 = fitness.noise_gains(q, st, s, th, tau)
    act = st.senses
    res["stage1"].append({"K": K, "delta_over_tau": dt, "gamma": g, "info": info, "logF_start": log["logF"][0], "logF_end": log["final"],
                          "seconds": time.time() - t,
                          **{f"gain_{w}_{n}": float((x[n] if n != "activity" else x[n][act]).max())
                             for w, x in (("start", g0), ("end", g1)) for n in ("transcription", "activity", "output")}})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["stage1"][-1].items() if k != "info"}, flush=True)
    save()
    np.savez_compressed(f, steps=np.arange(0, STEPS, EVERY), logF=np.array(log["logF"][::EVERY]))
    return np.load(f)


def noisy(K, dt, g, sigma0, rho):
    """Run with evolvable noise; save fitness and every regulator's noise over time."""
    f = RAW / f"noisy_K{K}_dt{dt}_g{g}_s{sigma0}_r{rho}.npz"
    if f.exists():
        return
    st, p, s, th, tau, info = P.setup("full", 2, K, dt=dt, gamma=g)
    p = model.init_params(st, P.C, noise=True, sigma0=sigma0)
    steps, eta, zeta, omean, omax, t = [], [], [], [], [], time.time()

    def cb(step, value, q):
        if step % EVERY == 0:
            with torch.no_grad():
                sig = fitness.sigmas(q["u_eta"])
                steps.append(step)
                eta.append(sig[: st.n_reg].cpu().numpy().copy())
                zeta.append(fitness.sigmas(q["u_zeta"])[st.senses].cpu().numpy().copy())
                omean.append(float(sig[st.n_reg :].mean()))
                omax.append(float(sig[st.n_reg :].max()))

    row = {"K": K, "delta_over_tau": dt, "gamma": g, "sigma0": sigma0, "rho": rho}
    try:
        q, log = train_gd.train_noisy(p, st, s, th, tau, LR, 2, 0, rho=rho, optimizer="adam", steps=STEPS, eval_every=20, callback=cb, S_eval=256)
        quiet = {k: v.clone() for k, v in q.items()}
        quiet["u_eta"], quiet["u_zeta"] = quiet["u_eta"] * 0 - 50, quiet["u_zeta"] * 0 - 50
        ev = np.array([(e[0], e[1], e[2]) for e in log["eval"]])
        row |= {"noisy_end": float(ev[-1, 1]), "noise_off_end": train_gd.evaluate(quiet, st, s, th, tau),
                "max_sigma_reg_end": float(max(eta[-1].max(), zeta[-1].max())), "ess_min": log["train_ess_min"], "min_logF": float(ev[:, 1].min())}
        np.savez_compressed(f, eval_steps=ev[:, 0], eval_logF=ev[:, 1], eval_ess=ev[:, 2], steps=np.array(steps), eta=np.array(eta), zeta=np.array(zeta),
                            out_mean=np.array(omean), out_max=np.array(omax), train_logF=np.array(log["train"]))
    except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
        row["error"] = f"{type(err).__name__}: {err}"[:150]
        torch.cuda.empty_cache()
    row["seconds"] = time.time() - t
    res["stage2"].append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    save()


def main():
    """Stage 2 at the largest targets first (the informative part), then stage 1."""
    for K in (4, 16):
        for g in (1.0, 0.5):
            clean(K, 19, g)
    for K, g in ((16, 1.0), (4, 1.0), (16, 0.5), (4, 0.5)):
        for sigma0 in (0.01, 0.1, 0.5):
            for rho in (1, 10):
                noisy(K, 19, g, sigma0, rho)
    for dt in (8, 12, 16):
        for g in (1.0, 0.5):
            for K in (4, 16):
                clean(K, dt, g)
    for sigma0, rho in ((0.1, 10), (0.5, 10)):
        for K in (4, 16):
            noisy(K, 12, 1.0, sigma0, rho)
    print("done", flush=True)


if __name__ == "__main__":
    main()
