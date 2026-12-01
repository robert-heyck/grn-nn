"""Strong-selection weak-mutation dynamics, noise-free (SPEC section 8).

Each candidate mutation changes one parameter. Mutations of output-node parameters change
one output only and are evaluated exactly from cached inputs. Mutations of regulators are
evaluated by re-running the network with the mutation written as a shift of that
regulator's input. Both give the exact change, computed only from affected quantities.
"""

from __future__ import annotations

import math

import torch
from torch.nn.functional import logsigmoid

from .model import BETA, Structure, output_inputs, regulators_forward

SSWM_OFFSET = 7  # random stream, CLAUDE.md


class SSWM:
    """State of one SSWM run. p is modified in place.

    s (K, d), theta (K, G): all environments; tau fitness width; sigma_m mutation size.
    scale_range: optional (low, high); each mutation then draws its own standard deviation,
        log-uniform in that range, in place of sigma_m.
    batch: optional number of environments on which each step's mutations are evaluated (a random
        subset, redrawn every step); None = all environments.
    batch_gen: optional torch.Generator for those subsets. One permutation of the K environments is
        drawn from it per step, whether or not a mutation fixes, so a gradient descent run that draws
        its mini-batches from an equally seeded generator sees the same subsets in the same order.
        None = subsets come from the mutation stream (earlier behavior).
    """

    def __init__(self, p, st: Structure, s, theta, tau, seed, sigma_m=0.05, n_candidates=256, batch=None,
                 scale_range=None, batch_gen=None):
        self.batch_gen = batch_gen
        if scale_range is not None and not 0 < scale_range[0] < scale_range[1]:
            raise ValueError(f"bad scale_range {scale_range}")
        self.scale_range = scale_range
        self.p, self.st, self.s, self.theta, self.tau = p, st, s, theta, tau
        self.sigma_m, self.n, self.batch = sigma_m, n_candidates, batch
        self.gen = torch.Generator(device="cpu").manual_seed(seed + SSWM_OFFSET)
        N, R = st.n_reg + st.n_out, st.n_reg
        # Catalogue of mutable parameters as rows (kind, node, source): 0 = W, 1 = b, 2 = W_bar, 3 = b_bar
        w = torch.nonzero(st.mask.cpu())
        wb = torch.nonzero(st.sensor_mask.cpu())
        nodes = torch.arange(N)[:, None]
        sens = torch.nonzero(st.senses.cpu())
        block = lambda kind, a: torch.cat([torch.full((len(a), 1), kind), a], 1)
        pad = lambda a: torch.cat([a, torch.zeros(len(a), 1, dtype=torch.long)], 1)
        self.catalogue = torch.cat([block(0, w), block(1, pad(nodes)), block(2, wb), block(3, pad(sens))])
        self.refresh()

    def refresh(self) -> None:
        """Recompute cached regulator values x (K, R) and output inputs h (K, G)."""
        self.x = regulators_forward(self.p, self.st, self.s)
        self.h = output_inputs(self.p, self.st, self.x)

    def log_f(self) -> float:
        """Mean log F over all environments."""
        return float(-((BETA + logsigmoid(self.h) - self.theta) ** 2).sum() / (2 * self.tau**2 * len(self.s)))

    def propose(self) -> tuple:
        """Draw candidates: (rows (n, 3) of the catalogue, sizes (n,))."""
        pick = torch.randint(len(self.catalogue), (self.n,), generator=self.gen)
        size = torch.randn(self.n, generator=self.gen, dtype=self.x.dtype)
        if self.scale_range is None:
            size = self.sigma_m * size
        else:
            lo, hi = (math.log(v) for v in self.scale_range)
            size = torch.exp(lo + (hi - lo) * torch.rand(self.n, generator=self.gen, dtype=self.x.dtype)) * size
        return self.catalogue[pick], size

    def gains(self, rows, size, env=None) -> torch.Tensor:
        """Exact change of mean log F for each candidate, (n,), on environments env (all if None)."""
        st, R = self.st, self.st.n_reg
        dev = self.x.device
        rows, size = rows.to(dev), size.to(dev)
        env = (torch.arange(len(self.s)) if env is None else env).to(dev)
        x, h, theta, s = self.x[env], self.h[env], self.theta[env], self.s[env]
        old = (BETA + logsigmoid(h) - theta) ** 2  # (K, G)
        gain = torch.zeros(len(rows), dtype=x.dtype, device=dev)
        kind, node, src = rows.T
        scale = -1 / (2 * self.tau**2 * len(env))
        # Shift of the mutated node's input, (K, n). For kind 0 (W) it is size * x_source.
        shift = torch.where(kind == 0, x[:, src.clamp(max=R - 1)], torch.ones((), dtype=x.dtype, device=dev))
        shift = torch.where(kind == 2, s[:, src.clamp(max=s.shape[1] - 1)], shift) * size
        is_out = (kind <= 1) & (node >= R)
        o = torch.nonzero(is_out)[:, 0]
        if len(o):
            g = node[o] - R
            new = (BETA + logsigmoid(h[:, g] + shift[:, o]) - theta[:, g]) ** 2
            gain[o] = scale * (new - old[:, g]).sum(0)
        r = torch.nonzero(~is_out)[:, 0]
        if len(r):
            eta = torch.zeros(len(env), len(r), R, dtype=x.dtype, device=dev)
            zeta = torch.zeros_like(eta)
            for k, c in enumerate(r.tolist()):
                (eta if kind[c] <= 1 else zeta)[:, k, node[c]] = shift[:, c]
            x_new = regulators_forward(self.p, st, s, eta, zeta)
            # difference form: only the change of h is propagated to the outputs
            dh = (x_new - x[:, None]) @ (self.p["W"][R:] * st.mask[R:]).T
            new = (BETA + logsigmoid(h[:, None] + dh) - theta[:, None]) ** 2
            gain[r] = scale * (new - old[:, None]).sum((0, 2))
        return gain

    def apply(self, row, size) -> None:
        """Fix one mutation and update the caches."""
        kind, node, src = row.tolist()
        name = ("W", "b", "W_bar", "b_bar")[kind]
        idx = (node, src) if kind in (0, 2) else node
        self.p[name][idx] += size
        if kind <= 1 and node >= self.st.n_reg:
            self.h[:, node - self.st.n_reg] += size * (self.x[:, src] if kind == 0 else 1.0)
        else:
            self.refresh()

    def step(self) -> bool:
        """One SSWM step; False if no candidate is beneficial."""
        rows, size = self.propose()
        env = None
        if self.batch is not None and self.batch < len(self.s):
            env = torch.randperm(len(self.s), generator=self.gen if self.batch_gen is None else self.batch_gen)[: self.batch]
        gain = self.gains(rows, size, env).clamp(min=0)  # no deleterious fixation
        if not torch.isfinite(gain).all():
            raise FloatingPointError("non-finite fitness gain")
        if gain.sum() <= 0:
            return False
        k = int(torch.multinomial(gain.cpu(), 1, generator=self.gen))  # probability proportional to gain
        self.apply(rows[k], size[k])
        return True
