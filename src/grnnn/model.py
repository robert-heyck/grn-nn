"""Node model and forward pass (SPEC section 5).

Shapes: K environments, S noise samples, R regulators, G output nodes, N = R + G, d signals.
Node order is that of the processed network: regulators first (layer by layer), outputs last.
Weights: W[i, j] = effect of regulator j on node i, shape (N, R) because outputs regulate
nothing. Sensor weights W_bar[i, k] = effect of signal k on regulator i, shape (R, d).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import logsigmoid

BETA = math.log(10.0)  # log of maximal concentration over threshold (SPEC section 5)
TAU_G = 0.3  # tolerated mismatch per gene, natural-log units (SPEC section 6)
LN2 = math.log(2.0)
# Pilot switch (2026-11-25, not yet in SPEC.md): when True, regulator values are measured from
# the reference state in which every promoter and every sensor is half on, so
# regulators_forward returns a_hat = log(2 sigma(h)) + log(2 sigma(u)) (the second term only
# for sensing nodes) and a zero bias means "threshold at the regulator's reference level".
# Output values keep the constant BETA; it cancels against targets made with the same code.
CENTERED = False


@dataclass
class Structure:
    """Fixed wiring of one network in one mode.

    n_reg, n_out, n_signals: R, G, d. layers: list of (start, stop) regulator index ranges.
    mask: (N, R) bool, allowed edges. sensor_mask: (R, d) bool. senses: (R,) bool.
    sign: (N, R) RegulonDB signs (0 = no edge). sensor_sign: (R, d).
    """

    n_reg: int
    n_out: int
    n_signals: int
    layers: list
    mask: torch.Tensor
    sensor_mask: torch.Tensor
    senses: torch.Tensor
    sign: torch.Tensor
    sensor_sign: torch.Tensor


def make_structure(net: dict, mode: int, device="cpu", dtype=torch.float32) -> Structure:
    """Wiring of a loaded network under an architecture mode (SPEC sections 2 and 8).

    Args: net: result of network.load_network. mode: 1 or 2 (RegulonDB edges) or 3 (every
        edge to a later layer and to every output). Returns: Structure.
    """
    if mode not in (1, 2, 3):
        raise ValueError(f"mode must be 1, 2 or 3, got {mode}")
    nodes = net["nodes"]
    is_out = (nodes["kind"] == "output").to_numpy()
    R, N = int((~is_out).sum()), len(nodes)
    if is_out[:R].any():
        raise ValueError("outputs must come last")
    level = nodes["level"].to_numpy()[:R]
    if (np.diff(level) < 0).any():
        raise ValueError("regulators must be sorted by layer")
    layers = [(int(i[0]), int(i[-1]) + 1) for i in (np.flatnonzero(level == v) for v in np.unique(level))]
    sign = net["sign"][:, :R]
    if mode == 3:
        mask = np.ones((N, R), dtype=bool)
        mask[:R] = level[None, :] < level[:, None]  # source layer strictly before target layer
    else:
        mask = sign != 0
    if (sign != 0)[~mask].any():
        raise ValueError("a RegulonDB edge is not allowed by the mask")
    sensor_sign = net["sensor_sign"][:R]
    t = lambda a, ty: torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=ty)
    return Structure(R, N - R, sensor_sign.shape[1], layers, t(mask, torch.bool), t(sensor_sign != 0, torch.bool),
                     t((sensor_sign != 0).any(1), torch.bool), t(sign, dtype), t(sensor_sign, dtype))


def init_params(st: Structure, c: float, noise: bool = False, sigma0: float = 0.01) -> dict:
    """Initial parameters: weights = sign x c, biases 0 (SPEC section 5).

    Returns dict of tensors: W (N, R), b (N,), W_bar (R, d), b_bar (R,); with noise=True also
    u_eta (N,) and u_zeta (R,), the log standard deviations (initially log sigma0).
    """
    N = st.n_reg + st.n_out
    zeros = lambda n: torch.zeros(n, device=st.sign.device, dtype=st.sign.dtype)
    p = {"W": c * st.sign, "b": zeros(N), "W_bar": c * st.sensor_sign, "b_bar": zeros(st.n_reg)}
    if noise:
        p |= {"u_eta": zeros(N) + math.log(sigma0), "u_zeta": zeros(st.n_reg) + math.log(sigma0)}
    return p


def regulators_forward(p: dict, st: Structure, s: torch.Tensor, eta=None, zeta=None) -> torch.Tensor:
    """Active log concentrations of all regulators (SPEC section 5), layer by layer.

    Args: s: (K, d). eta, zeta: optional (K, S, R) amounts added to the transcription and
        activity inputs before the nonlinearity (noise, or SSWM perturbations).
    Returns: (K, R), or (K, S, R) if eta or zeta is given. zeta on non-sensing nodes is ignored.
    """
    W, W_bar = p["W"] * st.mask, p["W_bar"] * st.sensor_mask
    act_h = s @ W_bar.T + p["b_bar"]  # (K, R) activity input
    if eta is not None or zeta is not None:
        act_h = act_h[:, None, :]
        if zeta is not None:
            act_h = act_h + zeta
        else:
            act_h = act_h.expand(-1, eta.shape[1], -1)
    # non-sensing nodes have no activity term: contribution 0, not log(1/2)
    # CENTERED: log(2 sigma(u)), which is 0 in the reference state; otherwise log sigma(u)
    activity = torch.where(st.senses, logsigmoid(act_h) + (LN2 if CENTERED else 0.0),
                           torch.zeros((), dtype=act_h.dtype, device=act_h.device))
    top = LN2 if CENTERED else BETA  # constant of the transcription term
    x = None
    for start, stop in st.layers:
        h = p["b"][start:stop].expand(*activity.shape[:-1], stop - start)
        if x is not None:
            h = h + x @ W[start:stop, :start].T
        if eta is not None:
            h = h + eta[..., start:stop]
        layer = top + logsigmoid(h) + activity[..., start:stop]
        x = layer if x is None else torch.cat([x, layer], dim=-1)
    return x


def output_inputs(p: dict, st: Structure, x: torch.Tensor) -> torch.Tensor:
    """Regulatory input h of the output nodes: x (..., R) -> (..., G)."""
    R = st.n_reg
    return x @ (p["W"][R:] * st.mask[R:]).T + p["b"][R:]


def outputs(h: torch.Tensor) -> torch.Tensor:
    """Output log concentrations from their inputs (SPEC section 5)."""
    return BETA + logsigmoid(h)


def forward(p: dict, st: Structure, s: torch.Tensor) -> torch.Tensor:
    """Noise-free output values x_out, (K, G), for signals s (K, d)."""
    return outputs(output_inputs(p, st, regulators_forward(p, st, s)))
