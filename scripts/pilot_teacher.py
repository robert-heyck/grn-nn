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
import faulthandler
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

import grnnn.model as model
from grnnn.fitness import log_fitness, mean_only_log_fitness, noisy_log_fitness, sigmas
from grnnn.model import forward, make_structure, regulators_forward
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


def connection_classes(teacher, st_t, st_d, group, resp=0.05):
    """Classes of the connections that the dense wiring adds to E. coli's, from the teacher's responses.

    A node "responds" to a signal if one unit of it (from the all-zero signal) changes the node's value in the teacher by
    more than resp. A connection (target node <- source regulator) is
      "own":     source and target respond to a common signal,
      "pooling": no common signal, but the source responds to a signal of the same group as a signal the target responds
                 to (such a connection lets the target use another sensed signal of the group),
      "other":   neither.
    Args: teacher: parameters; st_t, st_d: Structures of the sparse and the dense wiring; group: group of each signal (d,).
    Returns: dict of bool tensors (N, R): "new" (dense connections E. coli does not have), "own", "pooling", "other"
        (these three partition "new"), and "native_pooling" (E. coli connections of the pooling kind).
    """
    d, R, kw = st_t.n_signals, st_t.n_reg, dict(device=st_t.sign.device, dtype=st_t.sign.dtype)
    eye, zero = torch.eye(d, **kw), torch.zeros(1, d, **kw)
    with torch.no_grad():
        J = torch.cat([regulators_forward(teacher, st_t, eye) - regulators_forward(teacher, st_t, zero),
                       forward(teacher, st_t, eye) - forward(teacher, st_t, zero)], 1)  # (d, N) response of every node
    r = (J.abs() > resp).to(J.dtype)
    own = (r.T @ r[:, :R]) > 0
    same_group = (group[:, None] == group[None, :]).to(J.dtype)
    grp = (r.T @ same_group @ r[:, :R]) > 0
    native = st_t.mask.bool()
    new = st_d.mask.bool() & ~native
    return {"new": new, "own": new & own, "pooling": new & grp & ~own, "other": new & ~grp, "native_pooling": native & grp & ~own}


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
                  sigma0=0.1, eval_n=256, eval_every=500, S_eval=256, noise_lr=None, eval_steps=None, traj=None,
                  ckpt=None, ckpt_every=0, ablate=None):
    """Train a student on fresh environments by mini-batch Adam; optionally with evolvable noise.

    Args: student, teacher: parameter dicts; st_s, st_t: their Structures; env: Environments;
        tau: fitness width; noise: whether node noise levels evolve (D3) or stay zero (D2);
        S: noise draws per environment per step; rho: step size of log noise levels relative to
        lr; noise_lr: that step size given directly (overrides rho), so that wirings trained
        with different lr can share it; sigma0: initial noise standard deviation; log: function
        taking one text line.
        eval_steps: optional set of steps at which to evaluate (default: every eval_every steps).
        traj: optional dict that receives the trajectory: traj["train"] = log F of every training
        mini-batch; traj["eval"] = one dict per evaluation with the evaluation log F, the summed
        absolute weight on E. coli edges and on other edges, and with noise also log F with the noise
        switched off and the noise level of every regulator (sensing and promoter).
        ablate: optional bool tensor (N, R) of connections; with traj, every evaluation also records the log F of the
        current network with these connections set to zero (key "ablated"; used for the pooling connections).
        ckpt, ckpt_every: if ckpt_every > 0, the complete training state (parameters, Adam state, the two
        random streams, history, trajectory) is written to the file ckpt every ckpt_every steps, and a
        call that finds this file continues from it. A continued run is identical to an uninterrupted
        one, because the random streams resume from their saved states.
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

    native = st_t.mask.bool() if st_t.mask.shape == st_s.mask.shape else None  # E. coli edges, to split the weight by kind of edge

    def record(step, value):
        """Append the state at an evaluation to traj["eval"] (values rounded to keep the file small)."""
        r4 = lambda v: [round(float(x), 4) for x in v]
        with torch.no_grad():
            row = {"step": step, "logF": value}
            if native is not None:
                w = (p["W"] * st_s.mask).abs()
                row["w_native"], row["w_new"] = float(w[native].sum()), float(w[~native].sum())
            if noise:
                row["noise_off"] = float(log_fitness(forward(p, st_s, sensed_eval), theta_eval, tau).mean())
                R = st_s.n_reg
                row["sensor_noise"], row["reg_promoter_noise"] = r4(sigmas(p["u_zeta"])), r4(sigmas(p["u_eta"][:R]))
                out = sigmas(p["u_eta"][R:])
                row["out_promoter_noise"] = [float(out.median()), float(torch.quantile(out, 0.9)), float(out.max())]  # median, 90%, max
            if ablate is not None:  # the same network without the given connections (its noise unchanged)
                q = dict(p)
                q["W"] = p["W"] * ~ablate
                row["ablated"] = (evaluate_noisy(q, st_s, sensed_eval, theta_eval, tau, seed, S_eval=S_eval)[0] if noise
                                  else float(log_fitness(forward(q, st_s, sensed_eval), theta_eval, tau).mean()))
        traj["eval"].append(row)

    history, first = [], 0
    if ckpt_every and ckpt.exists():  # continue an interrupted run from its last saved state
        state = torch.load(ckpt, map_location=st_s.sign.device, weights_only=False)
        with torch.no_grad():
            for k in p:
                p[k].copy_(state["p"][k])
        opt.load_state_dict(state["opt"])
        g_noise.set_state(state["g_noise"].cpu())  # generator states are byte tensors kept on the CPU
        env.gen.set_state(state["env_gen"].cpu())
        history, first = state["history"], state["step"]
        if traj is not None:
            traj.clear()
            traj.update(state["traj"])
        log(f"  continuing from the saved state at step {first}")
    for step in range(first, steps + 1):
        if ckpt_every and step % ckpt_every == 0 and step > first:
            # state just before step `step` (before its evaluation, so a continued run repeats that evaluation);
            # written to a temporary file first so that a kill during the write cannot leave a broken file
            torch.save({"step": step, "p": {k: v.detach() for k, v in p.items()}, "opt": opt.state_dict(),
                        "g_noise": g_noise.get_state(), "env_gen": env.gen.get_state(), "history": history, "traj": traj},
                       str(ckpt) + ".tmp")
            os.replace(str(ckpt) + ".tmp", ckpt)
            print(f"  saved state at step {step}", flush=True)  # also tells a watchdog that the run is alive
        if (step in eval_steps or step == steps) if eval_steps is not None else (step % eval_every == 0 or step == steps):
            value, ess = evaluate()
            history.append((step, value))
            if traj is not None:
                record(step, value)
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
        if traj is not None:
            traj["train"].append(round(float(log_f.mean()), 4))  # log F on this step's 16 new environments, before the update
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
    faulthandler.register(signal.SIGUSR1)  # `kill -USR1 <pid>` prints where the process is (to find a frozen GPU call)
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
                    start = make_student(st_s, args.seed + 10)
                    if wiring == "dense" and args.dense_start == "sparse":
                        # the dense student starts from exactly the sparse student's start: the same weights on the
                        # E. coli edges (same random draw, see make_student) and zero on every other edge
                        start["W"] = start["W"] * st_t.mask
                    if args.paired:
                        # restart the stream of training environments, so that every run of this (c, alpha) trains on the
                        # same sequence of environments, whichever runs came before it in this process (without this the
                        # stream simply continues from the previous run, so it depends on which runs were already done)
                        env.gen.manual_seed(args.seed + 1)
                    traj, eval_steps = None, None
                    if args.fine:  # fine-grained trajectory: dense in time early, when most changes
                        traj = {"train": [], "eval": []}
                        eval_steps = set(range(0, 101, 10)) | set(range(150, 1001, 50)) | set(range(1100, args.steps + 1, 100))
                    pdir = ROOT / "runs/pilot_teacher" / args.tag  # raw output of this tag (runs/ is not committed)
                    pdir.mkdir(parents=True, exist_ok=True)
                    ckpt = pdir / (key.replace("|", "_") + ".ckpt")  # saved training state, removed when the run is complete
                    # pooling connections of the dense wiring, to record the log F without them along the trajectory
                    ablate = connection_classes(teacher, st_t, st_s, env.group)["pooling"] if args.ablate_pooling and wiring == "dense" else None
                    final, history, (sensed_eval, theta_eval) = train_student(
                        start, teacher, st_s, st_t, env, math.sqrt(args.tau2), args.steps,
                        args.lr[wiring], args.seed, noise, log, S=args.S, noise_lr=args.noise_lr, eval_steps=eval_steps, traj=traj,
                        ckpt=ckpt, ckpt_every=args.ckpt_every, ablate=ablate)
                    if traj is not None:
                        traj_file = OUT / f"pilot_teacher_traj_{args.tag}.json"
                        trajs = json.loads(traj_file.read_text()) if traj_file.exists() else {}
                        trajs[key] = traj
                        traj_file.write_text(json.dumps(trajs))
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
                    # trained parameters, for later analysis
                    torch.save({k: v.cpu() for k, v in final.items()}, pdir / (key.replace("|", "_") + ".pt"))
                    results[key] = row
                    out_file.write_text(json.dumps(results))
                    ckpt.unlink(missing_ok=True)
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
        if args.sigma_m != 0.05:
            key += f"|sm{args.sigma_m}"  # mutation-size arm: runs with a non-default SSWM mutation size
        # batch arm: SSWM on a random subset of environments per step, or gradient descent on all of them
        if args.batch is not None:
            key += "|full" if args.batch == 0 else f"|b{args.batch}"
        if args.brep:
            key += f"|brep{args.brep}"
        n_batch = 16 if args.batch is None else (args.K if args.batch == 0 else args.batch)  # gradient descent mini-batch size
        # stream of the mini-batches: one permutation of the K environments per step. The same seed is used by gradient
        # descent and by SSWM, so both see the same subsets in the same order. For gradient descent a repeat changes
        # this stream (as before); for SSWM a repeat changes only the mutations and --brep changes the subsets.
        batch_seed = args.seed + init + 6 + 1000 * (args.brep if (args.method == "sswm" or args.brep) else args.rep)
        if key in results:
            continue
        t0, curve = time.time(), []
        if args.method == "sswm":
            p = {k: v.clone() for k, v in start.items()}
            # rep changes only the random mutations (or mini-batches), not the start or the environments
            sub = args.batch if args.batch else None  # None: every mutation is evaluated on all K environments
            run = SSWM(p, st_s, s, theta, tau, args.seed + init + 1000 * args.rep, sigma_m=args.sigma_m, batch=sub,
                       batch_gen=torch.Generator().manual_seed(batch_seed) if sub else None)
            for n in range(args.steps):
                if n % (args.log_every or 2000) == 0:
                    curve.append((n, run.log_f(), fit(p, held, theta_held)))
                    print(key, curve[-1], f"{time.time() - t0:.0f}s", flush=True)
                    if args.target is not None and curve[-1][1] > args.target:
                        break  # stop at a set training fitness, so methods are compared at equal progress
                if not run.step():
                    continue
        else:
            p = {k: v.clone().requires_grad_(True) for k, v in start.items()}
            opt = torch.optim.SGD(list(p.values()), lr=args.gd_lr * tau**2)  # plain gradient descent; step scaled by tau^2, since the gradient scales as 1 / tau^2
            gen = torch.Generator().manual_seed(batch_seed)
            for n in range(args.steps):
                if n % (args.log_every or 1000) == 0:
                    with torch.no_grad():
                        curve.append((n, fit(p, s, theta), fit(p, held, theta_held)))
                    print(key, curve[-1], f"{time.time() - t0:.0f}s", flush=True)
                    if args.target is not None and curve[-1][1] > args.target:
                        break
                i = torch.randperm(args.K, generator=gen)[:n_batch]  # with n_batch = K this is every environment
                loss = -log_fitness(forward(p, st_s, s[i]), theta[i], tau).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                project(p, st_s, 2)
            p = {k: v.detach() for k, v in p.items()}
        with torch.no_grad():
            results[key] = {"curve": curve, "train": fit(p, s, theta), "held": fit(p, held, theta_held),
                            "seconds": time.time() - t0, "W": p["W"].flatten().tolist(), "b": p["b"].tolist(),
                            "W_bar": p["W_bar"].flatten().tolist(), "b_bar": p["b_bar"].tolist(),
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
    a.add_argument("--group", type=int, default=5)  # signals per correlated group (D2/D3 robustness arm)
    a.add_argument("--sigma_m", type=float, default=0.05)  # SSWM mutation size (D1 mutation-size arm)
    # D1 batch arm. --batch: environments per step; default = 16 for gradient descent and all for SSWM; 0 = all (full batch).
    # --brep: index of the mini-batch stream (default: for gradient descent it follows --rep, for SSWM it is 0).
    a.add_argument("--batch", type=int, default=None)
    a.add_argument("--brep", type=int, default=0)
    a.add_argument("--log_every", type=int, default=None)  # D1: steps between fitness records (default 2,000 SSWM, 1,000 gradient descent)
    # D2/D3: start of the dense student: "random" = small random weights on every edge (runs up to 2026-11-27);
    # "sparse" = exactly the sparse student's start, with zero weight on every edge E. coli does not have
    a.add_argument("--dense_start", choices=["random", "sparse"], default="random")
    a.add_argument("--paired", action="store_true")  # D2/D3: every run of a (c, alpha) trains on the same sequence of environments
    a.add_argument("--ckpt_every", type=int, default=0)  # D2/D3: save the training state every this many steps and continue from it (0: off)
    a.add_argument("--ablate_pooling", action="store_true")  # D2/D3 with --fine: also record the dense student's log F without its pooling connections
    a.add_argument("--fine", action="store_true")  # D2/D3: record a fine-grained trajectory (pilot_teacher_traj_<tag>.json)
    args = a.parse_args()
    GROUP = args.group  # module-level constant read by Environments
    args.lr = {"sparse": args.lr_sparse, "dense": args.lr_dense}
    {"teacher": stage_teacher, "d23": stage_d23, "d1": stage_d1}[args.stage](args)
