"""Mini-batch gradient descent without momentum (SPEC section 8)."""

from __future__ import annotations

import torch

from .fitness import log_fitness
from .model import Structure, forward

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
