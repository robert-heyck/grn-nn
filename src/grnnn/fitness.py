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
    """Standard deviations from u = log sigma, clipped to the allowed range."""
    return torch.exp(u.clamp(math.log(SIGMA_MIN), math.log(SIGMA_MAX)))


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
