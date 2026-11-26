"""Pilot of the teacher design (2026-11-25; not yet in SPEC.md, see docs/PILOT_LOG.md).

A teacher network (E. coli wiring, random weight sizes and biases) defines the optimum
theta = x_teacher(s) for a true signal s. Students sense s + noise and are trained on a
continuing supply of fresh environments. Stages: `teacher` (choose teacher scale and tolerance),
`d23` (D2 and D3: sparse or dense wiring, signal noise, correlated signals, evolvable noise),
`d1` (SSWM against gradient descent on the small network).

All networks use the reference-centered convention (model.CENTERED = True).
Shapes: d signals, R regulators, G output nodes, N = R + G, B environments per step.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import grnnn.model as model
from grnnn.fitness import log_fitness, mean_only_log_fitness, noisy_log_fitness, sigmas
from grnnn.model import forward, make_structure
from grnnn.network import load_network
from grnnn.sswm import SSWM
from grnnn.train_gd import evaluate_noisy, project

model.CENTERED = True  # every network in this pilot is reference-centered
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/summaries"
GROUP = 5  # signals per correlated group
NOISE_RANGE = 3.0  # relative noise levels r_k are log-uniform in [1 / NOISE_RANGE, NOISE_RANGE]


def make_teacher(st, seed, median, spread=0.4, bias_sd=0.5):
    """Teacher parameters: weights = sign x log-normal size, random biases.

    Args: st: Structure of the sparse (mode 2) wiring; median, spread: median and log-standard
        deviation of the weight sizes; bias_sd: standard deviation of the promoter biases.
    Returns: parameter dict W (N, R), b (N,), W_bar (R, d) = sensor signs, b_bar (R,) = 0.
    """
    g = torch.Generator().manual_seed(seed)
    N = st.n_reg + st.n_out
    size = median * torch.exp(spread * torch.randn(N, st.n_reg, generator=g, dtype=torch.float64))
    kw = dict(device=st.sign.device, dtype=st.sign.dtype)
    return {"W": st.sign * size.to(**kw), "b": bias_sd * torch.randn(N, generator=g, dtype=torch.float64).to(**kw),
            "W_bar": st.sensor_sign.clone(), "b_bar": torch.zeros(st.n_reg, **kw)}


def make_student(st, seed, scale=0.05):
    """Student start: small random weights on every allowed edge, zero biases, sensors at their signs."""
    g = torch.Generator().manual_seed(seed)
    N = st.n_reg + st.n_out
    kw = dict(device=st.sign.device, dtype=st.sign.dtype)
    W = scale * torch.randn(N, st.n_reg, generator=g, dtype=torch.float64).to(**kw) * st.mask
    return {"W": W, "b": torch.zeros(N, **kw), "W_bar": st.sensor_sign.clone(), "b_bar": torch.zeros(st.n_reg, **kw)}


class Environments:
    """Supply of environments: true signals, sensed signals and (through the teacher) optima.

    True signals have variance 1 and correlation c within random groups of GROUP signals.
    Sensed signal = true + noise of standard deviation alpha * r_k, redrawn at every call.
    """

    def __init__(self, d, c, alpha, seed, device, dtype):
        rng = np.random.default_rng(seed)
        self.group = torch.as_tensor(rng.permutation(d) // GROUP, device=device)  # group of each signal (d,)
        self.r = torch.as_tensor(np.exp(rng.uniform(-math.log(NOISE_RANGE), math.log(NOISE_RANGE), d)), device=device, dtype=dtype)
        self.c, self.sigma, self.d, self.kw = c, alpha * self.r, d, dict(device=device, dtype=dtype)
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)

    def draw(self, n):
        """n environments: (true signals (n, d), sensed signals (n, d))."""
        z = torch.randn(n, int(self.group.max()) + 1, generator=self.gen, **self.kw)
        eps = torch.randn(n, self.d, generator=self.gen, **self.kw)
        s = math.sqrt(self.c) * z[:, self.group] + math.sqrt(1 - self.c) * eps
        return s, s + self.sigma * torch.randn(n, self.d, generator=self.gen, **self.kw)

    def remaining_variance(self):
        """Variance of each true signal that the sensed signals of its group cannot remove, (d,).

        Exact for the Gaussian signals used here: the posterior variance of s_k given every
        sensed signal. With c = 0 it is sigma_k^2 / (1 + sigma_k^2).
        """
        out = torch.zeros(self.d, **self.kw)
        for g in range(int(self.group.max()) + 1):
            i = torch.nonzero(self.group == g)[:, 0]
            prior = self.c * torch.ones(len(i), len(i), **self.kw) + (1 - self.c) * torch.eye(len(i), **self.kw)
            post = prior - prior @ torch.linalg.solve(prior + torch.diag(self.sigma[i] ** 2), prior)
            out[i] = torch.diagonal(post)
        return out


def unit_lengths(teacher, st, env, n=64):
    """Squared length of the teacher's output change per unit of each signal, (d,).

    Averaged over n random backgrounds: mean of ||x(s + e_k) - x(s)||^2.
    """
    s, _ = env.draw(n)
    with torch.no_grad():
        base = forward(teacher, st, s)
        return torch.stack([((forward(teacher, st, s + torch.eye(st.n_signals, **env.kw)[k]) - base) ** 2).sum(1).mean()
                            for k in range(st.n_signals)])


def stage_teacher(args):
    """Choose the teacher's weight scale and the tolerance: print their consequences."""
    net = load_network(ROOT / "data/processed")
    st = make_structure(net, 2, dtype=torch.float64)
    names = net["signals"]["name"].tolist()
    for median in (1.0, 0.85, 0.7):
        teacher = make_teacher(st, args.seed, median)
        for c in (0.0, 0.7):
            env = Environments(st.n_signals, c, 1.0, args.seed, "cpu", torch.float64)
            s, _ = env.draw(2000)
            with torch.no_grad():
                x = forward(teacher, st, s) - (model.BETA - model.LN2)  # x_hat: log change from half maximum
            sd = x.std(0)
            spread = float(((x - x.mean(0)) ** 2).sum(1).mean())  # S^2: summed variance of the optima
            print(f"median {median} c {c}: per-gene std median {sd.median():.2f} mean {sd.mean():.2f} | lowest {x.min():.1f}, "
                  f"below -5: {(x < -5).double().mean():.4f}, above 0.6: {(x > 0.6).double().mean():.3f} | S^2 {spread:.0f}")
            if c == 0.0:
                L2 = unit_lengths(teacher, st, env)
                rem = env.remaining_variance()
                order = torch.argsort(-L2)
                print("   largest unit lengths^2:", [(names[i][:12], round(float(L2[i]), 1)) for i in order[:6]],
                      "| median", round(float(L2.median()), 3), "| sum", round(float(L2.sum()), 0))
                for kappa in (10, 30, 100, 300):
                    tau2 = spread / kappa
                    print(f"   tau^2 = S^2/{kappa} = {tau2:.2f} (tau_g {math.sqrt(tau2 / st.n_out):.3f}): signals whose unpredictable "
                          f"variance exceeds tau^2 at alpha=1: {int((L2 * rem > tau2).sum())}; if fully unreliable: {int((L2 > tau2).sum())}")


def train_student(student, teacher, st_s, st_t, env, tau, steps, lr, seed, noise, log, S=16, batch=16, rho=3.0,
                  sigma0=0.1, eval_n=256, eval_every=500, S_eval=256, noise_lr=None):
    """Train a student on fresh environments by mini-batch Adam; optionally with evolvable noise.

    Args: student, teacher: parameter dicts; st_s, st_t: their Structures; env: Environments;
        tau: fitness width; noise: whether node noise levels evolve (D3) or stay zero (D2);
        S: noise draws per environment per step; rho: step size of log noise levels relative to
        lr; noise_lr: that step size given directly (overrides rho), so that wirings trained
        with different lr can share it; sigma0: initial noise standard deviation; log: function
        taking one text line.
    Returns: (final parameters, list of (step, evaluation mean log F), (sensed signals, optima)
        of the evaluation set).
    The step size falls to a tenth over the run (cosine), to settle the mini-batch fluctuations.
    """
    p = {k: v.detach().clone().requires_grad_(True) for k, v in student.items()}
    groups = [{"params": list(p.values()), "lr": lr}]
    if noise:
        N, kw = st_s.n_reg + st_s.n_out, dict(device=st_s.sign.device, dtype=st_s.sign.dtype)
        p["u_eta"] = torch.full((N,), math.log(sigma0), **kw).requires_grad_(True)
        p["u_zeta"] = torch.full((st_s.n_reg,), math.log(sigma0), **kw).requires_grad_(True)
        groups.append({"params": [p["u_eta"], p["u_zeta"]], "lr": rho * lr if noise_lr is None else noise_lr})
    opt = torch.optim.Adam(groups)
    base_lr = [g["lr"] for g in groups]
    g_noise = torch.Generator(device=st_s.sign.device).manual_seed(seed + 4)
    # fixed evaluation set, drawn from its own stream so every run of a setting shares it
    env_eval = Environments(env.d, env.c, 0.0, 0, **env.kw)
    env_eval.group, env_eval.r, env_eval.sigma = env.group, env.r, env.sigma
    env_eval.gen = torch.Generator(device=st_s.sign.device).manual_seed(999)
    s_eval, sensed_eval = env_eval.draw(eval_n)
    with torch.no_grad():
        theta_eval = forward(teacher, st_t, s_eval)

    def evaluate():
        with torch.no_grad():
            if noise:
                return evaluate_noisy(p, st_s, sensed_eval, theta_eval, tau, seed, S_eval=S_eval)
            return float(log_fitness(forward(p, st_s, sensed_eval), theta_eval, tau).mean()), 1.0

    history = []
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            value, ess = evaluate()
            history.append((step, value))
            extra = ""
            if noise:
                R = st_s.n_reg
                extra = (f" ess {ess:.3f} noise: sensors median {sigmas(p['u_zeta'][st_s.senses]).median():.3f} max {sigmas(p['u_zeta'][st_s.senses]).max():.2f}"
                         f" promoters median {sigmas(p['u_eta'][:R]).median():.3f} max {sigmas(p['u_eta'][:R]).max():.2f}"
                         f" outputs median {sigmas(p['u_eta'][R:]).median():.3f}")
            log(f"  step {step:5d} logF {value:9.3f}{extra}")
        if step == steps:
            break
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        s, sensed = env.draw(batch)
        with torch.no_grad():
            theta = forward(teacher, st_t, s)
        if noise:
            z = [torch.randn(batch, S, st_s.n_reg, generator=g_noise, device=s.device, dtype=s.dtype) for _ in range(2)]
            log_f, _ = noisy_log_fitness(p, st_s, sensed, theta, tau, *z)
        else:
            log_f = log_fitness(forward(p, st_s, sensed), theta, tau)
        opt.zero_grad(set_to_none=True)
        (-log_f.mean()).backward()
        opt.step()
        project(p, st_s, 2)  # keeps disallowed entries at zero; signs are free
        if noise:
            with torch.no_grad():
                for k in ("u_eta", "u_zeta"):
                    p[k].clamp_(math.log(1e-6), math.log(10.0))
    return {k: v.detach() for k, v in p.items()}, history, (sensed_eval, theta_eval)


def stage_d23(args):
    """D2 and D3 pilot: one run per (wiring, c, alpha, noise) on the full network."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_network(ROOT / "data/processed")
    st_t = make_structure(net, 2, device=dev)
    structures = {"sparse": st_t, "dense": make_structure(net, 3, device=dev)}
    teacher = make_teacher(st_t, args.seed, args.median)
    out_file = OUT / f"pilot_teacher_d23_{args.tag}.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    lines = open(OUT / f"pilot_teacher_d23_{args.tag}.log", "a")

    def log(text):
        print(text, flush=True)
        lines.write(text + "\n")
        lines.flush()

    for c in args.c:
        for alpha in args.alpha:
            env = Environments(st_t.n_signals, c, alpha, args.seed, dev, torch.float32)
            for wiring in args.wiring:
                for noise in args.noise:
                    key = f"{wiring}|c{c}|a{alpha}|noise{int(noise)}"
                    if key in results:
                        continue
                    st_s = structures[wiring]
                    t0 = time.time()
                    log(f"{key} (tau^2 {args.tau2}, {args.steps} steps)")
                    final, history, (sensed_eval, theta_eval) = train_student(
                        make_student(st_s, args.seed + 10), teacher, st_s, st_t, env, math.sqrt(args.tau2), args.steps,
                        args.lr[wiring], args.seed, noise, log, S=args.S, noise_lr=args.noise_lr)
                    row = {"history": history, "final": history[-1][1], "seconds": time.time() - t0,
                           "sigma_k": env.sigma.tolist(), "remaining": env.remaining_variance().tolist()}
                    if noise:
                        row["sensor_noise"] = sigmas(final["u_zeta"]).tolist()
                        row["promoter_noise"] = sigmas(final["u_eta"]).tolist()
                        tau = math.sqrt(args.tau2)
                        with torch.no_grad():
                            # the same network with its noise switched off: how much it relies on the noise
                            row["noise_off"] = float(log_fitness(forward(final, st_s, sensed_eval), theta_eval, tau).mean())
                        # outputs held at their noisy averages: separates spread (hedging) from a shift of the mean
                        row["mean_only"] = mean_only_log_fitness(final, st_s, sensed_eval, theta_eval, tau, args.seed)
                        # more noise draws: the estimate is a log of an average, so too few draws bias it low
                        row["final_2048"], row["ess_2048"] = evaluate_noisy(final, st_s, sensed_eval, theta_eval, tau, args.seed, S_eval=2048)
                        log(f"  noise off {row['noise_off']:.2f}  averages only {row['mean_only']:.2f}  2048 draws {row['final_2048']:.2f} (ess {row['ess_2048']:.4f})")
                    # response of the student to one unit of each signal, relative to the teacher's
                    with torch.no_grad():
                        zero, eye = torch.zeros(1, st_t.n_signals, device=dev), torch.eye(st_t.n_signals, device=dev)
                        jt = forward(teacher, st_t, eye) - forward(teacher, st_t, zero)
                        js = forward(final, st_s, eye) - forward(final, st_s, zero)
                        row["response_ratio"] = ((js * jt).sum(1) / (jt * jt).sum(1)).tolist()
                        # [k][j]: the student's response to signal j, projected on the teacher's response to signal k
                        # (d, d); off-diagonal entries within a group show pooling of correlated signals
                        row["cross_response"] = ((jt @ js.T) / (jt * jt).sum(1)[:, None]).tolist()
                    row["group"] = env.group.tolist()  # group of each signal (d,)
                    # trained parameters, for later analysis (raw output: runs/ is not committed)
                    pdir = ROOT / "runs/pilot_teacher" / args.tag
                    pdir.mkdir(parents=True, exist_ok=True)
                    torch.save({k: v.cpu() for k, v in final.items()}, pdir / (key.replace("|", "_") + ".pt"))
                    results[key] = row
                    out_file.write_text(json.dumps(results))
                    log(f"  done in {row['seconds']:.0f} s")


def stage_d1(args):
    """D1 pilot: SSWM against gradient descent on the small dense network, K fixed environments."""
    torch.set_num_threads(2)
    net = load_network(ROOT / "data/processed/d1")
    f64 = torch.float64
    st_t, st_s = make_structure(net, 2, dtype=f64), make_structure(net, 3, dtype=f64)
    teacher = make_teacher(st_t, args.seed, args.median)
    env = Environments(st_t.n_signals, 0.0, 0.0, args.seed, "cpu", f64)
    s, _ = env.draw(args.K)
    held, _ = env.draw(256)
    with torch.no_grad():
        theta, theta_held = forward(teacher, st_t, s), forward(teacher, st_t, held)
        spread = float(((theta_held - theta_held.mean(0)) ** 2).sum(1).mean())
    tau = math.sqrt(spread / args.kappa)
    # raw runs hold full weight matrices (several MB each): they go to runs/, which is not committed
    (ROOT / "runs/pilot_teacher/d1").mkdir(parents=True, exist_ok=True)
    out_file = ROOT / "runs/pilot_teacher/d1" / f"pilot_teacher_d1_{args.tag}.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    fit = lambda p, a, b: float(log_fitness(forward(p, st_s, a), b, tau).mean())
    for init in args.inits:
        start = make_student(st_s, args.seed + 10 + init)
        key = f"{args.method}|K{args.K}|init{init}" + (f"|rep{args.rep}" if args.rep else "")
        if key in results:
            continue
        t0, curve = time.time(), []
        if args.method == "sswm":
            p = {k: v.clone() for k, v in start.items()}
            # rep changes only the random mutations (or mini-batches), not the start or the environments
            run = SSWM(p, st_s, s, theta, tau, args.seed + init + 1000 * args.rep, sigma_m=0.05)
            for n in range(args.steps):
                if n % 2000 == 0:
                    curve.append((n, run.log_f(), fit(p, held, theta_held)))
                    print(key, curve[-1], f"{time.time() - t0:.0f}s", flush=True)
                    if args.target is not None and curve[-1][1] > args.target:
                        break  # stop at a set training fitness, so methods are compared at equal progress
                if not run.step():
                    continue
        else:
            p = {k: v.clone().requires_grad_(True) for k, v in start.items()}
            opt = torch.optim.SGD(list(p.values()), lr=args.gd_lr * tau**2)  # plain gradient descent; step scaled by tau^2, since the gradient scales as 1 / tau^2
            gen = torch.Generator().manual_seed(args.seed + init + 6 + 1000 * args.rep)
            for n in range(args.steps):
                if n % 1000 == 0:
                    with torch.no_grad():
                        curve.append((n, fit(p, s, theta), fit(p, held, theta_held)))
                    print(key, curve[-1], f"{time.time() - t0:.0f}s", flush=True)
                    if args.target is not None and curve[-1][1] > args.target:
                        break
                i = torch.randperm(args.K, generator=gen)[:16]
                loss = -log_fitness(forward(p, st_s, s[i]), theta[i], tau).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                project(p, st_s, 2)
            p = {k: v.detach() for k, v in p.items()}
        with torch.no_grad():
            results[key] = {"curve": curve, "train": fit(p, s, theta), "held": fit(p, held, theta_held),
                            "seconds": time.time() - t0, "W": p["W"].flatten().tolist(), "b": p["b"].tolist(),
                            "held_out": forward(p, st_s, held).flatten().tolist(), "tau": tau}
        results = (json.loads(out_file.read_text()) if out_file.exists() else {}) | {key: results[key]}
        out_file.write_text(json.dumps(results))
    out_file.with_suffix(".teacher.json").write_text(json.dumps({"W": teacher["W"].flatten().tolist(), "tau": tau}))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["teacher", "d23", "d1"])
    a.add_argument("--seed", type=int, default=100)
    a.add_argument("--median", type=float, default=0.5)
    a.add_argument("--tag", default="a")
    a.add_argument("--tau2", type=float, default=1.5)
    a.add_argument("--kappa", type=float, default=100.0)
    a.add_argument("--steps", type=int, default=3000)
    a.add_argument("--c", type=float, nargs="+", default=[0.0, 0.7])
    a.add_argument("--alpha", type=float, nargs="+", default=[0.0, 1.0])
    a.add_argument("--wiring", nargs="+", default=["sparse", "dense"])
    a.add_argument("--noise", type=int, nargs="+", default=[0, 1])
    a.add_argument("--lr_sparse", type=float, default=0.01)
    a.add_argument("--lr_dense", type=float, default=0.001)
    a.add_argument("--K", type=int, default=24)
    a.add_argument("--method", default="sswm")
    a.add_argument("--inits", type=int, nargs="+", default=[0, 1])
    a.add_argument("--gd_lr", type=float, default=0.005)
    a.add_argument("--target", type=float, default=None)
    a.add_argument("--noise_lr", type=float, default=None)
    a.add_argument("--rep", type=int, default=0)
    a.add_argument("--S", type=int, default=16)  # noise draws per environment per training step (D3)
    args = a.parse_args()
    args.lr = {"sparse": args.lr_sparse, "dense": args.lr_dense}
    {"teacher": stage_teacher, "d23": stage_d23, "d1": stage_d1}[args.stage](args)
