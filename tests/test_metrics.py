"""Tests for the comparison measures."""

import numpy as np
import pytest
import torch

from grnnn import envs, metrics, model, network, train_gd

F64 = torch.float64


def test_identical_networks():
    net = network.load_network("data/processed/d1")
    st = model.make_structure(net, 3, dtype=F64)
    p = model.init_params(st, 0.7)
    s = torch.as_tensor(envs.make_signals(12, st.n_signals, 0), dtype=F64)
    r = metrics.compare(p, p, st, s[:8], s[8:])
    assert r["output_train"] == 0 and r["dist_all"] == 0
    assert r["tf_correlation"] == pytest.approx(1) and r["cka"] == pytest.approx(1)


def test_cka_invariance_and_independence():
    g = np.random.default_rng(0)
    a = torch.as_tensor(g.standard_normal((200, 10)))
    q, _ = np.linalg.qr(g.standard_normal((10, 10)))
    assert metrics.linear_cka(a, 3 * a @ torch.as_tensor(q)) == pytest.approx(1)
    assert metrics.linear_cka(a, torch.as_tensor(g.standard_normal((200, 10)))) < 0.2
    # the same information on different TFs: label-free similarity high, label-aware low
    assert metrics.tf_correlation(a, a[:, torch.arange(9, -1, -1)]) < 0.2


def test_tf_correlation_skips_constants():
    a = torch.zeros(5, 2)
    a[:, 0] = torch.arange(5.0)
    assert metrics.tf_correlation(a, a) == pytest.approx(1)
    with pytest.raises(ValueError):
        metrics.tf_correlation(torch.ones(5, 2), torch.ones(5, 2))


def test_output_rms_units():
    net = network.load_network("data/processed/d1")
    st = model.make_structure(net, 3, dtype=F64)
    p = model.init_params(st, 0.7)
    q = {k: v.clone() for k, v in p.items()}
    q["b"] = q["b"] + 1e-6
    s = torch.as_tensor(envs.make_signals(3, st.n_signals, 0), dtype=F64)
    assert 0 < metrics.output_rms(p, q, st, s) < 1e-5 and metrics.weight_distance(p, q)["b"] == pytest.approx(1e-6 * 524**0.5, rel=1e-3)


def test_different_training_runs_are_far_apart():
    net = network.load_network("data/processed/d1")
    st = model.make_structure(net, 3, dtype=F64)
    p = model.init_params(st, 0.7)
    s = torch.as_tensor(envs.make_signals(6, st.n_signals, 0), dtype=F64)
    q, _ = train_gd.train(p, st, s, model.forward(p, st, s) - 0.3, 6.7, 0.1, 3, 0, max_steps=30, stop_rule=False)
    assert metrics.compare(p, q, st, s, s)["output_train"] > 0.01
