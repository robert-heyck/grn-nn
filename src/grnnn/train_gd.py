"""Mini-batch gradient descent without momentum (SPEC section 8)."""

from __future__ import annotations

import math

import torch

from .fitness import SIGMA_MAX, SIGMA_MIN, log_fitness, log_phi, noisy_log_fitness, sigmas
from .model import Structure, forward, output_inputs, regulators_forward

BATCH_OFFSET = 6  # random stream, CLAUDE.md
STRUCTURAL = ("W", "b", "W_bar", "b_bar")


def project(p: dict, st: Structure, mode: int) -> None:
    """Zero disallowed entries; in mode 1 also clip flipped signs to zero (in place)."""
    with torch.no_grad():
        p["W"] *= st.mask
        p["W_bar"] *= st.sensor_mask
        p["b_bar"] *= st.senses
        if mode == 1:
            p["W"].copy_(st.sign * (st.sign * p["W"]).clamp(min=0))
            p["W_bar"].copy_(st.sensor_sign * (st.sensor_sign * p["W_bar"]).clamp(min=0))


def evaluate(p, st, s, theta, tau) -> float:
    """Mean log F over all environments, no gradient."""
    with torch.no_grad():
        return float(log_fitness(forward(p, st, s), theta, tau).mean())


class Plateau:
    """Windowed plateau rule: mean over a window improves by less than `threshold`.

    window: number of values per window; threshold: required improvement (SPEC section 8).
    """

    def __init__(self, window: int = 500, threshold: float = 1e-4):
        self.window, self.threshold = window, threshold
        self.reset()

    def reset(self) -> None:
        """Forget history (after a step-size change)."""
        self.values, self.previous = [], None

    def add(self, v: float) -> bool:
        """Add one value; True when a completed window is a plateau."""
        self.values.append(v)
        if len(self.values) < self.window:
            return False
        mean, self.values = sum(self.values) / self.window, []
        done = self.previous is not None and mean - self.previous < self.threshold
        self.previous = mean
        return done


def train(p, st, s, theta, tau, lr, mode, seed, batch=16, max_steps=20000, halvings=4, window=500,
          threshold=1e-4, optimizer="sgd", stop_rule=True, record_every=1, target=None, callback=None) -> tuple:
    """Maximize mean log F (noise-free) by mini-batch gradient descent.

    Args: p: parameters (copied, not changed); s (K, d); theta (K, G); lr step size; mode 1-3;
        seed: base seed; batch B (full batch if K <= B); optimizer 'sgd' or 'adam' (pilot 4
        only); stop_rule: use plateaus and step-down, else run max_steps at fixed lr;
        target: stop once the mean log F exceeds it; callback(step, value, p) each step.
    Returns: (final parameters, log). log: 'logF' (value before each recorded step, full set),
        'plateaus' list of (step, lr, window mean), 'reason' why it stopped.
    """
    p = {k: v.detach().clone().requires_grad_(True) for k, v in p.items() if k in STRUCTURAL}
    opt = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[optimizer](list(p.values()), lr=lr)
    gen = torch.Generator().manual_seed(seed + BATCH_OFFSET)
    K, plateau, log = len(s), Plateau(window, threshold), {"logF": [], "plateaus": [], "reason": "max_steps"}
    done_halvings = 0
    for step in range(max_steps):
        if K <= batch:
            loss = -log_fitness(forward(p, st, s), theta, tau).mean()
            value = -float(loss.detach())
        else:
            value = evaluate(p, st, s, theta, tau)
            i = torch.randperm(K, generator=gen)[:batch].to(s.device)  # independent each step
            loss = -log_fitness(forward(p, st, s[i]), theta[i], tau).mean()
        if step % record_every == 0:
            log["logF"].append(value)
        if callback is not None:
            callback(step, value, p)
        if target is not None and value > target:
            log["reason"] = "target"
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        project(p, st, mode)
        if stop_rule and plateau.add(value):
            log["plateaus"].append((step, opt.param_groups[0]["lr"], plateau.previous))
            if done_halvings == halvings:
                log["reason"] = "plateau"
                break
            done_halvings += 1
            for g in opt.param_groups:
                g["lr"] /= 2
            plateau.reset()
    final = {k: v.detach() for k, v in p.items()}
    log["final"] = evaluate(final, st, s, theta, tau)
    return final, log


TRAIN_NOISE_OFFSET, EVAL_NOISE_OFFSET = 4, 5  # random streams, CLAUDE.md


def evaluate_noisy(p, st, s, theta, tau, seed, S_eval=1024, chunk=64, env_block=16) -> tuple:
    """Mean noisy log F on a fixed evaluation set, (value, smallest ESS / S_eval).

    The S_eval draws per environment depend only on the seed, so every call uses the same
    ones; they are processed in chunks to limit memory (SPEC section 6).
    """
    gen, R, parts = torch.Generator().manual_seed(seed + EVAL_NOISE_OFFSET), st.n_reg, []
    with torch.no_grad():
        for _ in range(S_eval // chunk):
            ze, zz = (torch.randn(len(s), chunk, R, generator=gen, dtype=s.dtype) for _ in range(2))
            rows = []
            for a in range(0, len(s), env_block):  # a few environments at a time, to bound memory
                b = slice(a, a + env_block)
                x = regulators_forward(p, st, s[b], sigmas(p["u_eta"][:R]) * ze[b].to(s.device), sigmas(p["u_zeta"]) * zz[b].to(s.device))
                rows.append(log_phi(output_inputs(p, st, x), theta[b], sigmas(p["u_eta"][R:]), tau).sum(-1))
            parts.append(torch.cat(rows, 0))
        u = torch.cat(parts, 1)
        value = torch.logsumexp(u, 1) - math.log(u.shape[1])
        ess = torch.exp(2 * torch.logsumexp(u, 1) - torch.logsumexp(2 * u, 1)) / u.shape[1]
    return float(value.mean()), float(ess.min())


def mean_level(u) -> float:
    """Geometric mean noise standard deviation from u = log sigma."""
    return float(sigmas(u).log().mean().exp()) if len(u) else 0.0


def train_noisy(p, st, s, theta, tau, lr, mode, seed, rho=1.0, S=64, batch=16, steps=1500,
                optimizer="sgd", eval_every=None, callback=None, on_eval=None, S_eval=1024) -> tuple:
    """Gradient descent with evolvable noise, fixed number of steps (SPEC sections 6 and 8).

    Args as in train; p must contain u_eta, u_zeta; rho: relative rate of noise parameters;
        S: upstream draws per environment, fresh every step; eval_every: steps between
        fixed-set evaluations, or None for the SPEC section 9 schedule (every 10 up to step
        500, then every 100); callback(step, training estimate, p) each step, before the
        update; on_eval(step, value, ess, p) at each evaluation; S_eval: evaluation draws per
        environment (1024 in the spec; smaller only in pilots).
    Returns: (final parameters, log) with 'eval' rows (step, mean log F, min ESS fraction);
        'train_ess_min', the smallest training ESS / S; 'train' (per step: training estimate
        of mean log F on that step's environments); 'levels' rows (step, geometric mean noise
        standard deviation of regulator transcription, regulator activity, outputs).
    """
    p = {k: v.detach().clone().requires_grad_(True) for k, v in p.items()}
    noise = [p["u_eta"], p["u_zeta"]]
    groups = [{"params": [p[k] for k in STRUCTURAL], "lr": lr}, {"params": noise, "lr": rho * lr}]
    opt = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[optimizer](groups, lr=lr)
    g_batch = torch.Generator().manual_seed(seed + BATCH_OFFSET)
    g_noise = torch.Generator(device=s.device).manual_seed(seed + TRAIN_NOISE_OFFSET)
    K, log = len(s), {"eval": [], "train_ess_min": 1.0, "train": [], "levels": []}
    for step in range(steps + 1):
        due = (10 if step < 500 else 100) if eval_every is None else eval_every
        if step % due == 0 or step == steps:
            log["levels"].append((step, mean_level(p["u_eta"][: st.n_reg]), mean_level(p["u_zeta"][st.senses]), mean_level(p["u_eta"][st.n_reg :])))
            log["eval"].append((step, *evaluate_noisy(p, st, s, theta, tau, seed, S_eval=S_eval)))
            if on_eval is not None:
                on_eval(step, *log["eval"][-1][1:], p)
        if step == steps:
            break
        i = torch.arange(K) if K <= batch else torch.randperm(K, generator=g_batch)[:batch]
        i = i.to(s.device)
        z = [torch.randn(len(i), S, st.n_reg, generator=g_noise, device=s.device, dtype=s.dtype) for _ in range(2)]
        log_f, ess = noisy_log_fitness(p, st, s[i], theta[i], tau, *z)
        log["train"].append(float(log_f.detach().mean()))
        if callback is not None:
            callback(step, log["train"][-1], p)
        log["train_ess_min"] = min(log["train_ess_min"], float(ess.min()) / S)
        opt.zero_grad(set_to_none=True)
        (-log_f.mean()).backward()
        opt.step()
        project(p, st, mode)
        with torch.no_grad():
            # keep log sigma inside its range, so that the stored parameter is the level actually used
            # (sigmas() clips too) and a level that overshot a limit starts again from the limit
            for u in noise:
                u.clamp_(math.log(SIGMA_MIN), math.log(SIGMA_MAX))
    return {k: v.detach() for k, v in p.items()}, log
