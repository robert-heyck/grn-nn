"""Environment generator (SPEC section 7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import BETA

SIGNAL_OFFSET, TARGET_OFFSET = 1, 2  # random streams, CLAUDE.md


@dataclass
class Environments:
    """K_max nested environments; the first K form the set of size K.

    signals (K_max, d); theta (K_max, G) clipped targets; x0 (K_max, G) untrained outputs.
    info: nominal and realized knobs (see make_environments).
    """

    signals: np.ndarray
    theta: np.ndarray
    x0: np.ndarray
    info: dict


def make_signals(n: int, d: int, seed: int) -> np.ndarray:
    """n signal vectors (n, d): N(0, 1) components, each vector normalized (SPEC section 7)."""
    s = np.random.default_rng(seed + SIGNAL_OFFSET).standard_normal((n, d))
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def unit_targets(signals: np.ndarray, n_out: int, seed: int, length: float = 0.5) -> tuple:
    """Common direction v_hat (G,) and Gaussian-process part eps (K_max, G).

    eps has covariance exp(-|s - s'|^2 / (2 l^2)) / N_out, independent per gene. The Cholesky
    factor is lower triangular, so the first K rows do not depend on K_max (nested sets).
    """
    rng = np.random.default_rng(seed + TARGET_OFFSET)
    v = rng.standard_normal(n_out)
    z = rng.standard_normal((len(signals), n_out))
    sq = ((signals[:, None, :] - signals[None, :, :]) ** 2).sum(-1)
    L = np.linalg.cholesky(np.exp(-sq / (2 * length**2)))  # raises if not positive definite
    return v / np.linalg.norm(v), L @ z / np.sqrt(n_out)


def make_environments(signals, x0, delta: float, gamma: float, tau: float, seed: int) -> Environments:
    """Targets theta = min(x0 + delta [sqrt(1-gamma) v + sqrt(gamma) eps], beta).

    Args: signals (K_max, d); x0 (K_max, G) untrained outputs for them; delta total
        displacement; gamma environment-specific fraction in [0, 1]; tau fitness width
        (only for the recorded capacity ratio).
    info: nominal/realized delta and gamma, clipped fraction, and the capacity-condition
        ratio delta^2 gamma / tau^2 (nominal, realized). Realized values split the displacement
        into its mean over environments and the rest.
    """
    if not 0 <= gamma <= 1:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    v, eps = unit_targets(signals, x0.shape[1], seed)
    raw = x0 + delta * (np.sqrt(1 - gamma) * v + np.sqrt(gamma) * eps)
    theta = np.minimum(raw, BETA)
    disp = theta - x0
    total = (disp**2).sum(1).mean()
    K = len(x0)
    # unbiased environment-specific variance (K - 1), summed over genes
    specific = ((disp - disp.mean(0)) ** 2).sum() / (K - 1) if K > 1 else float("nan")
    info = {
        "delta": delta, "gamma": gamma, "delta_over_tau": delta / tau,
        "realized_delta": float(np.sqrt(total)), "realized_gamma": float(specific / total) if total > 0 else 0.0,
        "clipped_fraction": float((raw > BETA).mean()),
        "ratio": delta**2 * gamma / tau**2, "realized_ratio": float(specific / tau**2),
    }
    return Environments(signals, theta, x0, info)
