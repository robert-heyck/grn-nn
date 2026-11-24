"""Measures for comparing trained networks (SPEC section 9, D1). Shapes as in model.py."""

from __future__ import annotations

import math

import torch

from .model import TAU_G, Structure, forward, regulators_forward


def output_rms(p1: dict, p2: dict, st: Structure, s: torch.Tensor) -> float:
    """Root-mean-square output difference per gene, in units of tau_g (functional difference)."""
    with torch.no_grad():
        return float(((forward(p1, st, s) - forward(p2, st, s)) ** 2).mean().sqrt()) / TAU_G


def activities(p: dict, st: Structure, s: torch.Tensor) -> torch.Tensor:
    """Active log concentrations of all regulators, (K, R)."""
    with torch.no_grad():
        return regulators_forward(p, st, s)


def tf_correlation(a1: torch.Tensor, a2: torch.Tensor, eps: float = 1e-9) -> float:
    """Mean over TFs of the correlation across environments of the same TF in two networks.

    a1, a2: (K, R). TFs whose activity is constant in either network are skipped (their
    correlation is undefined); ValueError if none is left.
    """
    c1, c2 = a1 - a1.mean(0), a2 - a2.mean(0)
    s1, s2 = c1.pow(2).sum(0).sqrt(), c2.pow(2).sum(0).sqrt()
    keep = (s1 > eps) & (s2 > eps)
    if not keep.any():
        raise ValueError("no TF varies across environments in both networks")
    return float(((c1 * c2).sum(0)[keep] / (s1 * s2)[keep]).mean())


def linear_cka(a1: torch.Tensor, a2: torch.Tensor) -> float:
    """Linear centered kernel alignment of two activity matrices (K, R) (Kornblith et al., 2019).

    1 = same representation up to rotation and scale; ignores which TF carries which information.
    """
    c1, c2 = a1 - a1.mean(0), a2 - a2.mean(0)
    den = (c1.T @ c1).norm() * (c2.T @ c2).norm()
    if float(den) == 0:
        raise ValueError("a representation does not vary across environments")
    return float((c1.T @ c2).norm() ** 2 / den)


def weight_distance(p1: dict, p2: dict) -> dict:
    """Euclidean distance between parameters, by type (W, b, W_bar, b_bar) and all together."""
    d = {k: float((p1[k] - p2[k]).norm()) for k in ("W", "b", "W_bar", "b_bar")}
    d["all"] = math.sqrt(sum(v**2 for v in d.values()))
    return d


def compare(p1: dict, p2: dict, st: Structure, train_s, held_s) -> dict:
    """All pairwise measures. train_s, held_s: signals (K, d) used for the two function tests.

    Representation is computed on training and held-out signals together.
    """
    both = torch.cat([train_s, held_s])
    a1, a2 = activities(p1, st, both), activities(p2, st, both)
    return {"output_train": output_rms(p1, p2, st, train_s), "output_heldout": output_rms(p1, p2, st, held_s),
            "tf_correlation": tf_correlation(a1, a2), "cka": linear_cka(a1, a2), **{f"dist_{k}": v for k, v in weight_distance(p1, p2).items()}}
