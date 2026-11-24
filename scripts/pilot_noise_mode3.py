"""Pilot 16: does noise help in mode 3 below, near and above capacity? Run from the repo root.

Each setting: a noise-free Adam run and one with large fast noise (sigma0 = 0.5, rho = 10). gamma = 1.
Settings: D1 network K = 16, 24, 32 at delta/tau = 16 (below, near, above its capacity of about 25 at
large targets); then the full network, mode 3, K = 224 at delta/tau = 40 (above its capacity of
about 212). Saves every regulator's noise every 10 steps and, at each evaluation, the noisy log F and
the log F of the averaged outputs (fitness.mean_only_log_fitness). Finished runs are skipped.
"seeds": two more seeds (targets, signals and noise draws) of the first two settings.
Usage: python scripts/pilot_noise_mode3.py d1 | full | seeds
Output: runs/pilot16/*.npz and results/summaries/pilots/pilot16.json.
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

RAW = Path("runs/pilot16")
RAW.mkdir(parents=True, exist_ok=True)
EVERY, SIGMA0, RHO = 10, 0.5, 10
SETTINGS = {"d1": [("d1", K, 16, 1.0, 1e-3, 6000, 128, 2048, 100) for K in (16, 24, 32)],
            "full": [("full", 224, 40, 1.0, 3e-4, 4000, 128, 256, 100)],
            "seeds": [("d1", K, 16, 1.0, 1e-3, 6000, 128, 2048, 100, seed) for seed in (100, 200) for K in (16, 24)],
            "smoke": [("d1", 4, 16, 1.0, 1e-3, 30, 8, 64, 10, 700)]}
out = P.OUT / "pilot16.json"
res = json.loads(out.read_text()) if out.exists() else []


def note(row):
    """Record and print a result."""
    res.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "info"}, flush=True)
    out.write_text(json.dumps(res, indent=1) + "\n")


def run(which, K, dt, g, lr, steps, S, S_eval, eval_every, seed=0):
    """Noise-free and noisy run of one setting."""
    tag = f"{which}_K{K}_dt{dt}_g{g}" + (f"_s{seed}" if seed else "")
    st, p, s, th, tau, info = P.setup(which, 3, K, dt=dt, gamma=g, seed=seed)
    f = RAW / f"clean_{tag}.npz"
    if not f.exists():
        t = time.time()
        try:
            _, log = train_gd.train(p, st, s, th, tau, lr, 3, seed, max_steps=steps, stop_rule=False, optimizer="adam")
            v = np.array(log["logF"])
            np.savez_compressed(f, steps=np.arange(0, steps, EVERY), logF=v[::EVERY])
            note({"run": "noise-free", "setting": tag, "start": float(v[0]), "end": log["final"], "max_drop": P.drops(list(v))[0], "seconds": time.time() - t, "info": info})
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
            note({"run": "noise-free", "setting": tag, "error": f"{type(err).__name__}: {err}"[:150]})
    f = RAW / f"noisy_{tag}.npz"
    if f.exists():
        return
    p = model.init_params(st, P.C, noise=True, sigma0=SIGMA0)
    steps_, eta, zeta, mean_only, t = [], [], [], [], time.time()

    def cb(step, value, q):
        if step % EVERY == 0:
            with torch.no_grad():
                steps_.append(step)
                eta.append(fitness.sigmas(q["u_eta"][: st.n_reg]).cpu().numpy().copy())
                zeta.append(fitness.sigmas(q["u_zeta"])[st.senses].cpu().numpy().copy())

    def on_eval(step, value, ess, q):
        mean_only.append((step, fitness.mean_only_log_fitness(q, st, s, th, tau, seed)))

    try:
        q, log = train_gd.train_noisy(p, st, s, th, tau, lr, 3, seed, rho=RHO, optimizer="adam", steps=steps, eval_every=eval_every, callback=cb,
                                      on_eval=on_eval, S=S, S_eval=S_eval)
        ev = np.array([(e[0], e[1], e[2]) for e in log["eval"]])
        quiet = {k: v.clone() for k, v in q.items()}
        quiet["u_eta"], quiet["u_zeta"] = quiet["u_eta"] * 0 - 50, quiet["u_zeta"] * 0 - 50
        np.savez_compressed(f, eval_steps=ev[:, 0], eval_logF=ev[:, 1], eval_ess=ev[:, 2], steps=np.array(steps_), eta=np.array(eta), zeta=np.array(zeta),
                            mean_steps=np.array([m[0] for m in mean_only]), mean_only=np.array([m[1] for m in mean_only]))
        note({"run": "noisy", "setting": tag, "end": float(ev[-1, 1]), "mean_only_end": mean_only[-1][1], "noise_off_end": train_gd.evaluate(quiet, st, s, th, tau),
              "max_sigma_end": float(max(eta[-1].max(), zeta[-1].max())), "n_reg_above_1_end": int((eta[-1] > 1).sum()),
              "ess_min": log["train_ess_min"], "seconds": time.time() - t})
    except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
        torch.cuda.empty_cache()
        note({"run": "noisy", "setting": tag, "error": f"{type(err).__name__}: {err}"[:150]})


if __name__ == "__main__":
    for setting in SETTINGS[sys.argv[1]]:
        run(*setting)
    print("done", flush=True)
