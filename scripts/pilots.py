"""Pilot runs (SPEC section 10). Usage: python scripts/pilots.py {1,...,13,5b} [arguments].

Results: results/summaries/pilots/pilot<k>.json. Choices made here are listed for review in
docs/PILOT_LOG.md. Base seeds are multiples of 100 so that seed + offset never collides.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from grnnn import envs, fitness, model, network, sswm, train_gd
from grnnn.network import responsive_nodes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/summaries/pilots"
C = 0.7  # weight scale, decided 2026-11-23
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def save(k, data):
    """Write one pilot's result."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pilot{k}.json").write_text(json.dumps(data, indent=1) + "\n")


def setup(which, mode, K, dt=2.0, gamma=0.5, seed=0, device=DEV, dtype=torch.float32):
    """Network, initial parameters and environments. which: 'full' or 'd1'."""
    net = network.load_network(ROOT / "data/processed" / ("d1" if which == "d1" else ""))
    st = model.make_structure(net, mode, device, dtype)
    p = model.init_params(st, C)
    tau = fitness.tau(st.n_out)
    sig = envs.make_signals(K, st.n_signals, seed)
    s = torch.as_tensor(sig, device=device, dtype=dtype)
    with torch.no_grad():
        x0 = model.forward(p, st, s).double().cpu().numpy()
    e = envs.make_environments(sig, x0, dt * tau, gamma, tau, seed)
    return st, p, s, torch.as_tensor(e.theta, device=device, dtype=dtype), tau, e.info


def pilot1():
    """Weight scale c: saturation, sensitivity and lowest mean value, full network."""
    net = network.load_network(ROOT / "data/processed")
    st = model.make_structure(net, 1, "cpu", torch.float64)
    names = net["nodes"]["name"].to_numpy()
    resp = responsive_nodes(net["edges"], set(net["sensors"]["node"]))
    r_out = np.array([n in resp for n in names[st.n_reg:]])
    s = torch.as_tensor(envs.make_signals(1000, st.n_signals, 0), dtype=torch.float64)
    rows = []
    for c in (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.1, 0.05):
        p = model.init_params(st, c)
        x = model.regulators_forward(p, st, s)
        h_reg = x @ p["W"][: st.n_reg].T  # transcription inputs of regulators (biases are 0)
        h_out = model.output_inputs(p, st, x)
        xo = model.outputs(h_out)
        sd = xo.std(0).numpy()[r_out]
        rows.append({"c": c, "saturated": float((torch.cat([h_reg, h_out], 1) > 3).double().mean()),
                     "median_spread": float(np.median(sd)), "frac_spread_above_1e-3": float((sd > 1e-3).mean()),
                     "lowest_mean_x": float(min(x.mean(0).min(), xo.mean(0).min())),
                     "responsive_regulators_above_1e-3": int((x.std(0) > 1e-3).sum())})
    save(1, rows)


def window_rise(values, w=100):
    """Largest relative rise of the loss between consecutive w-step window means."""
    m = -np.array(values[: len(values) // w * w]).reshape(-1, w).mean(1)
    return float((m[1:] / m[:-1] - 1).max())


def fixed_lr(args, lr, mode, steps):
    """Run at fixed lr; return log F values and distances from init at progress checkpoints."""
    st, p, s, theta, tau, _ = args
    marks, first = {}, []

    def watch(step, value, q):
        first.append(value)
        prog = 1 - value / first[0]
        for t in (0.1, 0.25, 0.4, 0.5, 0.75):
            if prog >= t and t not in marks:
                marks[t] = (step, {k: float((q[k] - p[k]).norm()) for k in q})

    _, log = train_gd.train(p, st, s, theta, tau, lr, mode, 0, max_steps=steps, stop_rule=False, callback=watch)
    return log["logF"], marks


def agrees(full, half, tol=0.1):
    """Halving check: distances moved (W and b) at matched progress agree within tol.

    full, half: marks of fixed_lr at lr and lr / 2. Returns (agree, number of common marks).
    Needs at least two common checkpoints, else False.
    """
    common = [k for k in full if k in half]
    ok = all(abs(half[k][1][n] / max(full[k][1][n], 1e-12) - 1) <= tol for k in common for n in ("W", "b"))
    return ok and len(common) >= 2, len(common)


def pilot2(steps=3000, max_halvings=10):
    """Largest rate that is steady AND unchanged by halving (SPEC section 8)."""
    res = []
    for which, mode, K, top in (("full", 1, 8, 1.0), ("full", 2, 8, 0.25), ("full", 3, 64, 0.03125), ("d1", 3, 24, 0.5)):
        args = setup(which, mode, K)
        entry = {"network": which, "mode": mode, "K": K, "info": args[-1], "tried": [], "chosen_lr": None}
        lr, previous = top, None
        for _ in range(max_halvings):
            t = time.time()
            try:
                v, marks = fixed_lr(args, lr, mode, steps)
                rise = window_rise(v)
            except FloatingPointError:
                v, marks, rise = [float("nan")], {}, float("inf")
            row = {"lr": lr, "window_rise": rise, "final": v[-1], "seconds": time.time() - t,
                   "max_single_step_drop": float(max((a - b for a, b in zip(v, v[1:])), default=float("nan"))),
                   "marks": {str(k): m for k, m in marks.items()}}
            entry["tried"].append(row)
            if previous is not None and previous["row"]["window_rise"] <= 0.01:
                ok, n = agrees(previous["marks"], marks)
                previous["row"]["halving_ok"], previous["row"]["common_marks"] = ok, n
                if ok:
                    entry["chosen_lr"] = previous["row"]["lr"]
            print(which, mode, K, "lr", lr, "rise", round(rise, 4), "final", v[-1], "chosen", entry["chosen_lr"], flush=True)
            if entry["chosen_lr"] is not None:
                break
            previous = {"row": row, "marks": marks}
            lr /= 2
        res.append(entry)
        save(2, res)


def pilot3():
    """gamma = 0: every mode should be fit for every K. Divergence is recorded, lr halved."""
    lrs = {(r["network"], r["mode"]): r["chosen_lr"] for r in json.loads((OUT / "pilot2.json").read_text())}
    res = []
    for mode in (1, 2, 3):
        if lrs[("full", mode)] is None:
            res.append({"mode": mode, "skipped": "no valid learning rate in pilot 2"})
            continue
        for K in (1, 16, 128):
            lr = lrs[("full", mode)]
            st, p, s, theta, tau, info = setup("full", mode, K, gamma=0.0)
            row = {"mode": mode, "K": K, "info": info, "diverged_at": []}
            t = time.time()
            for _ in range(6):
                try:
                    _, log = train_gd.train(p, st, s, theta, tau, lr, mode, 0, target=-0.5)
                    row |= {"lr": lr, "final": log["final"], "reason": log["reason"], "steps": len(log["logF"])}
                    break
                except FloatingPointError:
                    row["diverged_at"].append(lr)
                    lr /= 2
            row["seconds"] = time.time() - t
            res.append(row)
            print(row, flush=True)
            save(3, res)


def linearity(run, n=600):
    """Actual vs gradient-predicted gain for n random mutations of an SSWM state."""
    q = {k: v.clone().requires_grad_(True) for k, v in run.p.items()}
    fitness.log_fitness(model.forward(q, run.st, run.s), run.theta, run.tau).mean().backward()
    rows, size = [], []
    while len(rows) * run.n < n:
        a, b = run.propose()
        rows.append(a)
        size.append(b)
    rows, size = torch.cat(rows), torch.cat(size)
    actual = run.gains(rows, size)
    grad = [q[("W", "b", "W_bar", "b_bar")[k]].grad[(i, j) if k in (0, 2) else i] for k, i, j in rows.tolist()]
    pred = torch.stack(grad) * size
    reg = ~((rows[:, 0] <= 1) & (rows[:, 1] >= run.st.n_reg))
    err = ((actual - pred).abs() / pred.abs().clamp(min=1e-300)).numpy()
    out = {"n": len(rows), "logF": run.log_f(), "median_error": float(np.median(err)),
           "frac_above_10pct": float((err > 0.1).mean()),
           # gain-weighted error: not dominated by mutations with almost no predicted effect
           "weighted_error": float((actual - pred).abs().sum() / pred.abs().sum()),
           "frac_beneficial": float((actual > 0).double().mean())}
    for name, m in (("output", ~reg), ("regulator", reg)):
        m = m.numpy()
        out[name] = {"n": int(m.sum()), "median_error": float(np.median(err[m])) if m.any() else None,
                     "mean_abs_gain": float(actual.abs().numpy()[m].mean()) if m.any() else None}
    return out


def pilot5(seconds=2400):
    """SSWM linearity on D1 (float64, CPU), at the start and late in a run."""
    st, p, s, theta, tau, info = setup("d1", 3, 24, device="cpu", dtype=torch.float64)
    res = {"info": info}
    for sm in (0.05, 0.025):
        res[f"start_sigma_{sm}"] = linearity(sswm.SSWM({k: v.clone() for k, v in p.items()}, st, s, theta, tau, 0, sm))
    run = sswm.SSWM({k: v.clone() for k, v in p.items()}, st, s, theta, tau, 0)
    res["n_parameters"] = len(run.catalogue)
    t, f, fixed, curve = time.time(), run.log_f(), 0, []
    while time.time() - t < seconds:
        fixed += run.step()
        if fixed % 500 == 0:
            curve.append((fixed, time.time() - t, run.log_f()))
    res |= {"logF_start": f, "fixations": fixed, "seconds": time.time() - t, "logF_end": run.log_f(),
            "progress": 1 - run.log_f() / f, "curve": curve[:: max(1, len(curve) // 60)]}
    for sm in (0.05, 0.025):
        run.sigma_m = sm
        res[f"late_sigma_{sm}"] = linearity(run)
    save(5, res)
    print({k: v for k, v in res.items() if k != "curve"}, flush=True)


def pilot5b(max_seconds=3600):
    """Linearity against progress: at p = 0, 0.25, 0.5, 0.75, 0.9 for three mutation sizes."""
    st, p, s, theta, tau, _ = setup("d1", 3, 24, device="cpu", dtype=torch.float64)
    run = sswm.SSWM(p, st, s, theta, tau, 0)
    f0, t, fixed, res = run.log_f(), time.time(), 0, []
    for target in (0.0, 0.25, 0.5, 0.75, 0.9):
        while 1 - run.log_f() / f0 < target and time.time() - t < max_seconds:
            fixed += run.step()
        row = {"target": target, "progress": 1 - run.log_f() / f0, "fixations": fixed, "seconds": time.time() - t}
        for sm in (0.05, 0.025, 0.0125):
            run.sigma_m = sm
            row[f"sigma_{sm}"] = linearity(run, 2000)
        run.sigma_m = 0.05
        res.append(row)
        save("5b", res)


def pilot6():
    """SSWM speed and precision: gains in float32/64 on CPU and GPU against float64 CPU."""
    res = []
    ref = None
    for device, dtype in (("cpu", torch.float64), ("cpu", torch.float32), (DEV, torch.float32), (DEV, torch.float64)):
        st, p, s, theta, tau, _ = setup("d1", 3, 24, device=device, dtype=dtype)
        run = sswm.SSWM(p, st, s, theta, tau, 0)
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(1)
        pick = torch.randint(len(run.catalogue), (256,), generator=gen)
        size = (0.05 * torch.randn(256, generator=gen, dtype=torch.float64)).to(dtype)
        g = run.gains(run.catalogue[pick], size).double().cpu()
        ref = g if ref is None else ref
        err = (g - ref).abs() / ref.abs()
        for _ in range(5):
            run.step()
        t = time.time()
        for _ in range(100):
            run.step()
        res.append({"device": device, "dtype": str(dtype), "ms_per_step": (time.time() - t) * 10,
                    "median_rel_error": float(err.median()), "max_rel_error": float(err.max()),
                    "sign_errors": int(((g > 0) != (ref > 0)).sum())})
        print(res[-1], flush=True)
    save(6, res)


def pilot4(steps=10000):
    """Adam vs plain gradient descent at an equal step budget (SPEC section 8).

    Settings: mode 3 (K = 256), mode 1 (K = 4), and one noisy D3 setting (mode 2, K = 16,
    1500 steps). Plain uses pilot 2's rate; Adam's best of four rates.
    """
    lrs = {(r["network"], r["mode"]): r["chosen_lr"] for r in json.loads((OUT / "pilot2.json").read_text())}
    res = []

    def attempt(label, opt, lr, fn):
        t = time.time()
        try:
            out = fn()
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
            out = {"error": f"{type(err).__name__}: {err}"[:200]}
            torch.cuda.empty_cache()
        res.append({"setting": label, "optimizer": opt, "lr": lr, "seconds": time.time() - t} | out)
        print(res[-1], flush=True)
        save(4, res)

    for mode, K in ((1, 4), (3, 256)):
        st, p, s, theta, tau, info = setup("full", mode, K)
        for opt, lr in [("sgd", lrs[("full", mode)])] + [("adam", v) for v in (1e-3, 3e-3, 1e-2, 3e-2)]:
            def run(opt=opt, lr=lr):
                _, log = train_gd.train(p, st, s, theta, tau, lr, mode, 0, max_steps=steps, stop_rule=False,
                                        optimizer=opt, record_every=1)
                v = log["logF"]
                return {"final": log["final"], "best": max(v), "info": info,
                        "steps_to_-0.5": next((i for i, x in enumerate(v) if x > -0.5), None),
                        "curve": v[:: steps // 20]}
            if lr is not None:
                attempt(f"mode{mode}_K{K}", opt, lr, run)
    st, p, s, theta, tau, info = setup("full", 2, 16)
    p = model.init_params(st, C, noise=True)
    for opt, lr in [("sgd", lrs[("full", 2)])] + [("adam", v) for v in (1e-3, 3e-3, 1e-2, 3e-2)]:
        def run(opt=opt, lr=lr):
            _, log = train_gd.train_noisy(p, st, s, theta, tau, lr, 2, 0, optimizer=opt)
            return {"final": log["eval"][-1][1], "eval": log["eval"], "train_ess_min": log["train_ess_min"], "info": info}
        if lr is not None:
            attempt("D3_mode2_K16", opt, lr, run)


SSWM_VARIANTS = {"0.05": {"sigma_m": 0.05}, "0.2": {"sigma_m": 0.2}, "broad": {"scale_range": (0.005, 0.5)}}


def pilot8(variant, seed, seconds=2700):
    """One SSWM run (D1, mode 3, K = 24) at fixed time budget: log F against fixations."""
    torch.set_num_threads(1)  # several runs share the CPU, each on one core
    st, p, s, theta, tau, info = setup("d1", 3, 24, device="cpu", dtype=torch.float64)
    run = sswm.SSWM(p, st, s, theta, tau, 100 * int(seed), **SSWM_VARIANTS[variant])
    t0, steps, fixed, curve, next_mark = time.time(), 0, 0, [], 0.0
    while time.time() - t0 < seconds:
        if time.time() - t0 >= next_mark:
            curve.append((fixed, steps, time.time() - t0, run.log_f()))
            next_mark += 15
            if len(curve) % 20 == 0:  # keep partial results if the run is interrupted
                save(f"8_{variant}_seed{seed}", {"variant": variant, "seed": seed, "info": info, "curve": curve,
                                                 "columns": ["fixations", "steps", "seconds", "logF"], "partial": True})
        fixed += run.step()
        steps += 1
    curve.append((fixed, steps, time.time() - t0, run.log_f()))
    save(f"8_{variant}_seed{seed}", {"variant": variant, "seed": seed, "info": info, "curve": curve,
                                     "columns": ["fixations", "steps", "seconds", "logF"]})
    print(variant, seed, curve[-1], flush=True)


class Dropped(Exception):
    """log F fell more than 0.05 below its best."""


def pilot9(short=3000, long=60000):
    """Plain gradient descent: largest rate obeying the drop rule, then one long run at it."""
    res = []
    for which, mode, K, top in (("full", 1, 4, 1.0), ("d1", 3, 24, 1.0), ("full", 3, 256, 0.03125)):
        args = setup(which, mode, K)
        st, p, s, theta, tau, info = args
        entry = {"network": which, "mode": mode, "K": K, "info": info, "tried": [], "chosen_lr": None}
        res.append(entry)

        def go(lr, steps):
            best, worst, curve = [-math.inf], [0.0], []

            def watch(step, value, q):
                best[0] = max(best[0], value)
                worst[0] = max(worst[0], best[0] - value)
                if step % 200 == 0:
                    curve.append((step, value))
                if step and step % 5000 == 0:  # keep partial results if the run is interrupted
                    entry["in_progress"] = {"lr": lr, "steps_requested": steps, "max_drop": worst[0], "curve": curve}
                    save(9, res)
                if worst[0] > 0.05:
                    raise Dropped

            t = time.time()
            row = {"lr": lr, "steps_requested": steps}
            try:
                _, log = train_gd.train(p, st, s, theta, tau, lr, mode, 0, max_steps=steps, stop_rule=False, callback=watch)
                row |= {"ok": True, "final": log["final"]}
            except (Dropped, FloatingPointError) as err:
                row |= {"ok": False, "error": type(err).__name__}
            entry.pop("in_progress", None)
            return row | {"max_drop": worst[0], "seconds": time.time() - t, "curve": curve}

        lr = top
        while lr > top / 2**12:
            row = go(lr, short)
            entry["tried"].append(row)
            print(which, mode, K, lr, row["ok"], row.get("final"), row["max_drop"], flush=True)
            save(9, res)
            if row["ok"]:
                long_row = go(lr, long)  # the rule must hold for the whole run
                entry["tried"].append(long_row)
                print("  long", lr, long_row["ok"], long_row.get("final"), long_row["max_drop"], round(long_row["seconds"]), flush=True)
                save(9, res)
                if long_row["ok"]:
                    entry["chosen_lr"] = lr
                    break
            lr /= 2
        save(9, res)


ADAM_RATES = (1e-3, 3e-3, 1e-2, 3e-2)


def drops(values):
    """Largest fall below the best value so far, and the first step where it exceeds 0.05."""
    best, worst, first = -math.inf, 0.0, None
    for k, v in enumerate(values):
        best = max(best, v)
        worst = max(worst, best - v)
        if first is None and best - v > 0.05:
            first = k
    return worst, first


def pilot10(steps=6000, noisy_steps=3000):
    """Adam learning-rate scan under the drop rule: modes 1-3 noise-free, modes 2 and 3 noisy."""
    res = []

    def attempt(label, lr, fn, info):
        t = time.time()
        try:
            out = fn()
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
            out = {"error": f"{type(err).__name__}: {err}"[:200]}
            torch.cuda.empty_cache()
        res.append({"setting": label, "lr": lr, "seconds": time.time() - t, "info": info} | out)
        print({k: v for k, v in res[-1].items() if k not in ("info", "curve", "eval", "levels")}, flush=True)
        save(10, res)

    for mode, K in ((1, 4), (2, 4), (3, 256)):
        st, p, s, theta, tau, info = setup("full", mode, K)
        for lr in ADAM_RATES:
            def run(lr=lr):
                _, log = train_gd.train(p, st, s, theta, tau, lr, mode, 0, max_steps=steps, stop_rule=False, optimizer="adam")
                v = log["logF"]
                worst, first = drops(v)
                return {"final": log["final"], "max_drop": worst, "first_drop_step": first,
                        "steps_to_-0.5": next((i for i, x in enumerate(v) if x > -0.5), None), "curve": v[:: steps // 30]}
            attempt(f"mode{mode}_K{K}", lr, run, info)
    for mode, K in ((2, 16), (3, 16)):
        st, p, s, theta, tau, info = setup("full", mode, K)
        p = model.init_params(st, C, noise=True)
        for lr in ADAM_RATES:
            def run(lr=lr):
                _, log = train_gd.train_noisy(p, st, s, theta, tau, lr, mode, 0, optimizer="adam", steps=noisy_steps)
                worst, first = drops([r[1] for r in log["eval"]])
                return {"final": log["eval"][-1][1], "max_drop": worst, "first_drop_eval": first,
                        "train_ess_min": log["train_ess_min"], "eval": log["eval"], "levels": log["levels"]}
            attempt(f"noise_mode{mode}_K{K}", lr, run, info)


def pilot11(steps=10000):
    """D1 mode-3 capacity: largest K fit (log F > -0.5) by Adam, best of two rates."""
    res, misses = [], 0
    for K in (32, 48, 64, 96, 128, 192, 256):
        st, p, s, theta, tau, info = setup("d1", 3, K)
        row = {"K": K, "info": info, "runs": []}
        for lr in (3e-3, 1e-2):
            t = time.time()
            try:
                _, log = train_gd.train(p, st, s, theta, tau, lr, 3, 0, max_steps=steps, stop_rule=False,
                                        optimizer="adam", target=-0.5)
                v = log["logF"]
                worst, _ = drops(v)
                row["runs"].append({"lr": lr, "final": log["final"], "best": max(v), "reason": log["reason"],
                                    "steps": len(v), "max_drop": worst, "gain_last_1000": v[-1] - v[-1001] if len(v) > 1001 else None,
                                    "seconds": time.time() - t})
            except FloatingPointError as err:
                row["runs"].append({"lr": lr, "error": str(err)})
            if row["runs"][-1].get("reason") == "target":
                break
        row["fit"] = any(r.get("reason") == "target" or r.get("best", -9) > -0.5 for r in row["runs"])
        res.append(row)
        print(K, "fit" if row["fit"] else "not fit", row["runs"], flush=True)
        save(11, res)
        misses = 0 if row["fit"] else misses + 1
        if misses == 2:
            break


def pilot12(seconds=90, long=1500):
    """SSWM cost against K, all environments vs a random 16, and one longer random-16 run."""
    torch.set_num_threads(2)
    res = {"timing": []}
    for K in (24, 48, 96):
        for batch in (None, 16):
            st, p, s, theta, tau, info = setup("d1", 3, K, device="cpu", dtype=torch.float64)
            run = sswm.SSWM(p, st, s, theta, tau, 0, batch=batch)
            f0, t, n = run.log_f(), time.time(), 0
            while time.time() - t < seconds:
                run.step()
                n += 1
            res["timing"].append({"K": K, "batch": batch, "ms_per_step": 1000 * (time.time() - t) / n, "steps": n,
                                  "logF_start": f0, "logF_end": run.log_f()})
            print(res["timing"][-1], flush=True)
            save(12, res)
    st, p, s, theta, tau, info = setup("d1", 3, 48, device="cpu", dtype=torch.float64)
    run = sswm.SSWM(p, st, s, theta, tau, 0, batch=16)
    t, curve, worst, best, n = time.time(), [], 0.0, -math.inf, 0
    while time.time() - t < long:
        run.step()
        n += 1
        if n % 500 == 0:
            f = run.log_f()
            best = max(best, f)
            worst = max(worst, best - f)
            curve.append((n, time.time() - t, f))
    res["long_batch16_K48"] = {"steps": n, "max_drop_every_500": worst, "curve": curve[:: max(1, len(curve) // 60)]}
    save(12, res)
    print(n, curve[-1], "drop", worst, flush=True)


def pilot13(steps=3000):
    """Where does noise help? Screen noise-free networks, then train with evolvable noise.

    Screen: train noise-free by Adam, then compute noise_gains. Follow-up: settings ranked by
    the largest gain of any regulator; the top eight plus the two lowest (negative controls) are
    trained with evolvable noise and compared with the noise-free run of the same length.
    """
    grid = [(2, K, dt, g) for K in (2, 4, 8, 16) for dt in (2, 4, 6, 8) for g in (0.5, 1.0)]
    grid += [(1, K, dt, 1.0) for K in (4, 8) for dt in (4, 8)]
    grid += [(3, K, dt, 1.0) for K in (64, 256) for dt in (4, 8)]
    res = {"screen": [], "noisy": []}
    states = {}
    for mode, K, dt, g in grid:
        st, p, s, theta, tau, info = setup("full", mode, K, dt=dt, gamma=g)
        t = time.time()
        lr = 1e-3 if mode == 3 else 1e-2
        row = {"mode": mode, "K": K, "delta_over_tau": dt, "gamma": g, "lr": lr, "info": info}
        try:
            q, log = train_gd.train(p, st, s, theta, tau, lr, mode, 0, max_steps=steps, stop_rule=False, optimizer="adam")
            gain = fitness.noise_gains(q, st, s, theta, tau)
            with torch.no_grad():
                d = (model.forward(q, st, s) - theta).double() / tau
                ev = torch.linalg.svdvals(d) ** 2 / K
            tr, ac = gain["transcription"], gain["activity"][st.senses]
            row |= {"logF": log["final"], "max_drop": drops(log["logF"])[0], "top_eigenvalue": float(ev[0]),
                    "max_gain_transcription": float(tr.max()), "max_gain_activity": float(ac.max()), "max_gain_output": float(gain["output"].max()),
                    "n_positive_transcription": int((tr > 0).sum()), "n_positive_activity": int((ac > 0).sum()),
                    "n_positive_output": int((gain["output"] > 0).sum())}
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
            row["error"] = f"{type(err).__name__}: {err}"[:150]
            torch.cuda.empty_cache()
        row["seconds"] = time.time() - t
        res["screen"].append(row)
        print({k: v for k, v in row.items() if k != "info"}, flush=True)
        save(13, res)
    ok = [r for r in res["screen"] if "error" not in r]
    rank = sorted(ok, key=lambda r: -max(r["max_gain_transcription"], r["max_gain_activity"]))
    for r in rank[:8] + rank[-2:]:
        mode, K, dt, g = r["mode"], r["K"], r["delta_over_tau"], r["gamma"]
        st, p, s, theta, tau, info = setup("full", mode, K, dt=dt, gamma=g)
        row = {"mode": mode, "K": K, "delta_over_tau": dt, "gamma": g, "noise_free_logF": r["logF"]}
        t = time.time()
        try:
            q, log = train_gd.train_noisy(model.init_params(st, C, noise=True), st, s, theta, tau, r["lr"], mode, 0, optimizer="adam", steps=steps)
            quiet = {k: v.clone() for k, v in q.items()}  # same weights, noise switched off
            quiet["u_eta"], quiet["u_zeta"] = quiet["u_eta"] * 0 - 50, quiet["u_zeta"] * 0 - 50
            se, sz = fitness.sigmas(q["u_eta"]), fitness.sigmas(q["u_zeta"])[st.senses]
            row |= {"noisy_logF": log["eval"][-1][1], "noise_switched_off_logF": train_gd.evaluate(quiet, st, s, theta, tau),
                    "max_sigma_transcription": float(se[: st.n_reg].max()), "max_sigma_activity": float(sz.max()),
                    "max_sigma_output": float(se[st.n_reg :].max()), "n_sigma_above_0.05_regulators": int((se[: st.n_reg] > 0.05).sum() + (sz > 0.05).sum()),
                    "n_sigma_above_0.05_outputs": int((se[st.n_reg :] > 0.05).sum()), "train_ess_min": log["train_ess_min"],
                    "levels": log["levels"][:: max(1, len(log["levels"]) // 15)], "eval": [(e[0], e[1]) for e in log["eval"][:: max(1, len(log["eval"]) // 20)]]}
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as err:
            row["error"] = f"{type(err).__name__}: {err}"[:150]
            torch.cuda.empty_cache()
        row["seconds"] = time.time() - t
        res["noisy"].append(row)
        print({k: v for k, v in row.items() if k not in ("levels", "eval")}, flush=True)
        save(13, res)


if __name__ == "__main__":
    globals()[f"pilot{sys.argv[1]}"](*sys.argv[2:])
