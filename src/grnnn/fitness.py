"""Overlap fitness (SPEC section 6). K environments, S samples, G output nodes."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn.functional import logsigmoid

from .model import BETA, TAU_G, Structure, output_inputs, regulators_forward

SIGMA_MIN, SIGMA_MAX = 1e-6, 10.0  # allowed noise standard deviations (SPEC section 5)


def tau(n_out: int, tau_g: float = TAU_G) -> float:
    """Width of the fitness peak, tau_g sqrt(N_out), natural-log units."""
    return tau_g * math.sqrt(n_out)


def log_fitness(x_out: torch.Tensor, theta: torch.Tensor, tau: float) -> torch.Tensor:
    """Noise-free log F_e = -||x_e - theta_e||^2 / (2 tau^2): (K, G) x2 -> (K,)."""
    return check_finite(-((x_out - theta) ** 2).sum(-1) / (2 * tau**2))


def check_finite(v: torch.Tensor) -> torch.Tensor:
    """Return v, raising FloatingPointError if it has non-finite entries (CLAUDE.md rule 6)."""
    if not torch.isfinite(v).all():
        raise FloatingPointError("non-finite log fitness")
    return v


def sigmas(u: torch.Tensor) -> torch.Tensor:
    """Standard deviations from u = log sigma, clipped to the allowed range.

    The value is exp(u clipped to [log SIGMA_MIN, log SIGMA_MAX]). Its gradient with respect to u is that same value
    everywhere, also exactly at a limit. This is written out instead of left to torch.clamp because the gradient of
    torch.clamp exactly at a limit depends on the PyTorch version (1 in version 2.5, used for the reported runs; 0 in
    later versions). With 0, a noise level that reached a limit could never leave it. For u inside the range, value
    and gradient are identical to those of the earlier form exp(u.clamp(...)).

    Args: u: log standard deviations, any shape. Returns: standard deviations, same shape.
    """
    clipped = u.clamp(math.log(SIGMA_MIN), math.log(SIGMA_MAX))
    return torch.exp(u + (clipped - u).detach())


def log_phi(h: torch.Tensor, theta: torch.Tensor, sigma: torch.Tensor, tau: float, Q: int = 20) -> torch.Tensor:
    """Log of the output-gene factor phi_g, output noise integrated by Gauss-Hermite.

    Args: h: (K, S, G) inputs; theta: (K, G); sigma: (G,) noise standard deviations; Q points.
    Returns: (K, S, G).
    """
    t, w = np.polynomial.hermite.hermgauss(Q)  # weight exp(-t^2); eta = sqrt(2) sigma t
    t = torch.as_tensor(t, device=h.device, dtype=h.dtype)
    log_w = torch.as_tensor(np.log(w) - 0.5 * math.log(math.pi), device=h.device, dtype=h.dtype)
    x = BETA + logsigmoid(h[..., None] + math.sqrt(2) * sigma[:, None] * t)  # (K, S, G, Q)
    return torch.logsumexp(log_w - (x - theta[:, None, :, None]) ** 2 / (2 * tau**2), dim=-1)


def noisy_log_fitness(p, st: Structure, s, theta, tau, z_eta, z_zeta, Q: int = 20):
    """Noisy log F_e: Monte Carlo over upstream noise, exact over output noise (SPEC section 6).

    Args: p: parameters with u_eta, u_zeta; s: (K, d); theta: (K, G); z_eta, z_zeta: standard
        normals (K, S, R), independent per environment.
    Returns: (log_F (K,), ess (K,)), ess = effective sample size of the S draws.
    """
    R = st.n_reg
    x = regulators_forward(p, st, s, sigmas(p["u_eta"][:R]) * z_eta, sigmas(p["u_zeta"]) * z_zeta)
    log_u = log_phi(output_inputs(p, st, x), theta, sigmas(p["u_eta"][R:]), tau, Q).sum(-1)  # (K, S)
    log_f = torch.logsumexp(log_u, 1) - math.log(log_u.shape[1])
    ess = torch.exp(2 * torch.logsumexp(log_u, 1) - torch.logsumexp(2 * log_u, 1))
    return check_finite(log_f), ess.detach()


def noise_gains(p, st: Structure, s, theta, tau, eps: float = 1e-2, chunk: int = 64) -> dict:
    """Rate at which a little noise in each single node raises mean log F (SPEC section 9, D3).

    For noise of variance v in one input, d(log F_e)/dv at v = 0 equals F_e'' / (2 F_e), with F_e''
    the second derivative of F_e with respect to that input. It is computed by central
    differences of size eps (natural-log units). Positive means noise in that node helps.
    Uses the noise-free network (structural parameters of p only), in float64.

    Args: s (K, d); theta (K, G); eps: step; chunk: perturbations evaluated together.
    Returns: dict of 1-D tensors: 'transcription' (R,), 'activity' (R,; nan for non-sensing
        nodes), 'output' (G,), each averaged over environments.
    """
    p = {k: p[k].double() for k in ("W", "b", "W_bar", "b_bar")}
    s, theta, R, K = s.double(), theta.double(), st.n_reg, len(s)
    st = Structure(st.n_reg, st.n_out, st.n_signals, st.layers, st.mask, st.sensor_mask, st.senses,
                   st.sign.double(), st.sensor_sign.double())
    with torch.no_grad():
        h0 = output_inputs(p, st, regulators_forward(p, st, s))
        base = ((BETA + logsigmoid(h0) - theta) ** 2).sum(-1)  # (K,)
        delta = lambda sq: torch.expm1(-(sq - base[:, None]) / (2 * tau**2))  # F / F_0 - 1
        out = {}
        for name in ("transcription", "activity"):
            rate = torch.full((R,), float("nan"), dtype=torch.float64, device=s.device)
            idx = torch.arange(R, device=s.device) if name == "transcription" else torch.nonzero(st.senses)[:, 0]
            for a in range(0, len(idx), chunk):
                i = idx[a : a + chunk]
                total = 0.0
                for sgn in (1.0, -1.0):
                    d = torch.zeros(K, len(i), R, dtype=torch.float64, device=s.device)
                    d[:, torch.arange(len(i), device=s.device), i] = sgn * eps
                    x = regulators_forward(p, st, s, *((d, None) if name == "transcription" else (None, d)))
                    h = output_inputs(p, st, x)
                    total = total + delta(((BETA + logsigmoid(h) - theta[:, None]) ** 2).sum(-1))
                rate[i] = (total / (2 * eps**2)).mean(0)
            out[name] = rate
        # output genes: only their own term changes
        d0 = (BETA + logsigmoid(h0) - theta) ** 2
        tot = sum(torch.expm1(-((BETA + logsigmoid(h0 + e) - theta) ** 2 - d0) / (2 * tau**2)) for e in (eps, -eps))
        out["output"] = (tot / (2 * eps**2)).mean(0)
    return out


def mean_only_log_fitness(p, st: Structure, s, theta, tau, seed: int, S: int = 256, Q: int = 20, env_block: int = 16) -> float:
    """Mean log F if every output sat at its average under the noise, without spread (D3).

    The average over upstream noise uses S fixed draws (seed + evaluation offset, as in
    evaluate_noisy but with its own draws); output noise is averaged by Gauss-Hermite. Comparing
    with the noisy log F separates hedging (spread helps) from a shift of the mean.
    Args: p with u_eta, u_zeta; s (K, d); theta (K, G). Returns: mean over environments.
    """
    t, w = np.polynomial.hermite.hermgauss(Q)
    t = torch.as_tensor(t, device=s.device, dtype=s.dtype)
    w = torch.as_tensor(w / math.sqrt(math.pi), device=s.device, dtype=s.dtype)
    R, total = st.n_reg, []
    with torch.no_grad():
        so = sigmas(p["u_eta"][R:])
        gen = torch.Generator().manual_seed(seed + 5)  # evaluation noise offset (CLAUDE.md)
        ze = torch.randn(len(s), S, R, generator=gen, dtype=s.dtype)
        zz = torch.randn(len(s), S, R, generator=gen, dtype=s.dtype)
        for a in range(0, len(s), env_block):
            b = slice(a, a + env_block)
            x = regulators_forward(p, st, s[b], sigmas(p["u_eta"][:R]) * ze[b].to(s.device), sigmas(p["u_zeta"]) * zz[b].to(s.device))
            h = output_inputs(p, st, x)
            # average over output noise (Q points), then over the S draws
            mean = sum(w[q] * (BETA + logsigmoid(h + math.sqrt(2) * so * t[q])) for q in range(Q)).mean(1)
            total.append(log_fitness(mean, theta[b], tau))
    return float(torch.cat(total).mean())
