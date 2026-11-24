"""Pilot 15: can noise be made useful by larger targets, larger starting noise and faster noise?

Full network, K = 16, delta/tau = 19 (starting log F about -100), gamma = 0.5, Adam, one seed, in
modes 2 and 3. Noise-free run, small slow noise (sigma0 = 0.01, rho = 1) and large fast noise (0.5, 10).
Every regulator's noise is saved every 10 steps. Finished runs are skipped, so the script can be
restarted. Evaluation uses 256 draws (spec: 1024) to save time. Run from the repo root.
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
STEPS, EVERY = 2000, 10
LR = {2: 1e-2, 3: 1e-3}  # largest Adam rates obeying the drop rule in pilot 10
out = P.OUT / "pilot15.json"
res = json.loads(out.read_text()) if out.exists() else {"stage1": [], "stage2": []}


def save():
    """Write the summary."""
    out.write_text(json.dumps(res, indent=1) + "\n")


def clean(mode, K, dt, g):
    """Noise-free run of a setting: log F every EVERY steps, and gains at start and end."""
    f = RAW / f"clean_m{mode}_K{K}_dt{dt}_g{g}.npz"
    if f.exists():
        return np.load(f)
    st, p, s, th, tau, info = P.setup("full", mode, K, dt=dt, gamma=g)
    t = time.time()
    g0 = fitness.noise_gains(p, st, s, th, tau)
    q, log = train_gd.train(p, st, s, th, tau, LR[mode], mode, 0, max_steps=STEPS, stop_rule=False, optimizer="adam")
    g1 = fitness.noise_gains(q, st, s, th, tau)
    act = st.senses
    res["stage1"].append({"mode": mode, "K": K, "delta_over_tau": dt, "gamma": g, "info": info, "logF_start": log["logF"][0], "logF_end": log["final"],
                          "seconds": time.time() - t,
                          **{f"gain_{w}_{n}": float((x[n] if n != "activity" else x[n][act]).max())
                             for w, x in (("start", g0), ("end", g1)) for n in ("transcription", "activity", "output")}})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["stage1"][-1].items() if k != "info"}, flush=True)
    save()
    np.savez_compressed(f, steps=np.arange(0, STEPS, EVERY), logF=np.array(log["logF"][::EVERY]))
    return np.load(f)


def noisy(mode, K, dt, g, sigma0, rho):
    """Run with evolvable noise; save fitness and every regulator's noise over time."""
    f = RAW / f"noisy_m{mode}_K{K}_dt{dt}_g{g}_s{sigma0}_r{rho}.npz"
    if f.exists():
        return
    st, p, s, th, tau, info = P.setup("full", mode, K, dt=dt, gamma=g)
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

    row = {"mode": mode, "K": K, "delta_over_tau": dt, "gamma": g, "sigma0": sigma0, "rho": rho}
    try:
        q, log = train_gd.train_noisy(p, st, s, th, tau, LR[mode], mode, 0, rho=rho, optimizer="adam", steps=STEPS, eval_every=20, callback=cb, S_eval=256)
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
    """Five runs (one of them done earlier): modes 2 and 3 at delta/tau = 19, gamma = 0.5, K = 16."""
    for mode in (2, 3):
        clean(mode, 16, 19, 0.5)
        for sigma0, rho in ((0.01, 1), (0.5, 10)):
            noisy(mode, 16, 19, 0.5, sigma0, rho)
    print("done", flush=True)


if __name__ == "__main__":
    main()
