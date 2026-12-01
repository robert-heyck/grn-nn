"""Tests for model, fitness (pilot 7), environments, gradient descent, SSWM and D1."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from grnnn import envs, fitness, model, network, sswm, train_gd

ROOT = Path(__file__).resolve().parents[1]
F64 = torch.float64


def tiny_net():
    """3 regulators in 2 layers (0, 1 | 2), 4 outputs, 2 signals; node 0 and 2 sense."""
    sign = np.zeros((7, 7), dtype=np.int8)
    for i, j, v in [(2, 0, 1), (2, 1, -1), (3, 0, 1), (4, 1, -1), (5, 2, 1), (6, 2, -1), (6, 0, 1)]:
        sign[i, j] = v
    ss = np.zeros((7, 2), dtype=np.int8)
    ss[0, 0], ss[2, 1] = 1, -1
    nodes = pd.DataFrame({"kind": ["tf"] * 3 + ["output"] * 4, "level": [0, 0, 1, 1, 1, 2, 2]})
    return {"nodes": nodes, "sign": sign, "sensor_sign": ss}


def random_params(st, seed=0, noise=False):
    g = torch.Generator().manual_seed(seed)
    p = model.init_params(st, 0.7, noise)
    for k in ("W", "b", "W_bar", "b_bar"):
        p[k] = p[k] + 0.3 * torch.randn(p[k].shape, generator=g, dtype=F64)
    train_gd.project(p, st, 3)
    return p


@pytest.fixture
def tiny():
    st = model.make_structure(tiny_net(), 3, dtype=F64)
    s = torch.as_tensor(envs.make_signals(5, 2, 0), dtype=F64)
    return st, random_params(st), s


def naive_forward(p, st, s):
    """Independent node-by-node implementation of SPEC section 5."""
    out = np.zeros((len(s), st.n_reg + st.n_out))
    ls = lambda h: -np.logaddexp(0, -h)
    for e in range(len(s)):
        for i in range(st.n_reg + st.n_out):
            h = float(p["b"][i]) + sum(float(p["W"][i, j]) * out[e, j] for j in range(st.n_reg) if st.mask[i, j])
            out[e, i] = math.log(10) + ls(h)
            if i < st.n_reg and st.senses[i]:
                out[e, i] += ls(float(p["b_bar"][i]) + sum(float(p["W_bar"][i, k] * s[e, k]) for k in range(st.n_signals)))
    return out


def test_forward_matches_naive(tiny):
    st, p, s = tiny
    ref = naive_forward(p, st, s)
    np.testing.assert_allclose(model.regulators_forward(p, st, s), ref[:, :3], atol=1e-12)
    np.testing.assert_allclose(model.forward(p, st, s), ref[:, 3:], atol=1e-12)


def test_forward_matches_naive_on_d1():
    net = network.load_network(ROOT / "data/processed/d1")
    for mode in (1, 3):
        st = model.make_structure(net, mode, dtype=F64)
        p = random_params(st) if mode == 3 else model.init_params(st, 0.7)
        s = torch.as_tensor(envs.make_signals(2, st.n_signals, 0), dtype=F64)
        np.testing.assert_allclose(model.forward(p, st, s), naive_forward(p, st, s)[:, st.n_reg:], atol=1e-10)


def test_masks():
    net = tiny_net()
    m3 = model.make_structure(net, 3).mask.numpy()
    assert not m3[0].any() and not m3[1].any()  # no in-layer or backward edges
    assert m3[2].tolist() == [True, True, False] and m3[3:].all()
    assert model.make_structure(net, 1).mask.sum() == 7
    with pytest.raises(ValueError):
        model.make_structure(net, 4)


# ---- pilot 7: fitness estimator ----
def test_zero_noise_equals_l2(tiny):
    st, p, s = tiny
    p = p | {"u_eta": torch.full((7,), -1e9, dtype=F64), "u_zeta": torch.full((3,), -1e9, dtype=F64)}
    theta = model.forward(p, st, s) + 0.3
    z = torch.randn(5, 8, 3, dtype=F64, generator=torch.Generator().manual_seed(1))
    noisy, ess = fitness.noisy_log_fitness(p, st, s, theta, 0.6, z, z)
    exact = fitness.log_fitness(model.forward(p, st, s), theta, 0.6)
    np.testing.assert_allclose(noisy, exact, atol=1e-4)  # sigma is clipped to 1e-6, not 0
    np.testing.assert_allclose(ess, 8, rtol=1e-3)


def test_matches_brute_force_monte_carlo(tiny):
    st, p, s = tiny
    s = s[:2]
    g = torch.Generator().manual_seed(2)
    p = p | {"u_eta": torch.full((7,), math.log(0.4), dtype=F64), "u_zeta": torch.full((3,), math.log(0.4), dtype=F64)}
    theta, tau = model.forward(p, st, s) + 0.3, 0.6
    S = 400_000
    n = lambda *a: torch.randn(*a, dtype=F64, generator=g)
    est, _ = fitness.noisy_log_fitness(p, st, s, theta, tau, n(2, 20000, 3), n(2, 20000, 3))
    x = model.regulators_forward(p, st, s, 0.4 * n(2, S, 3), 0.4 * n(2, S, 3))
    xo = model.outputs(model.output_inputs(p, st, x) + 0.4 * n(2, S, 4))
    f = torch.exp(-((xo - theta[:, None]) ** 2).sum(-1) / (2 * tau**2))
    se = (f.std(1) / math.sqrt(S) / f.mean(1)).max()
    # 20000 conditional samples dominate the error; allow 4 combined standard errors (~1%)
    np.testing.assert_allclose(est, torch.log(f.mean(1)), atol=float(4 * se) + 0.02)


def test_small_noise_gaussian_closed_form(tiny):
    """Small output noise: x is Gaussian with variance (sigma slope)^2 and a mean shifted by
    sigma^2 x''/2, where x'' = -sigmoid(h) sigmoid(-h); its overlap is known exactly."""
    st, p, s = tiny
    sig, tau = 0.003, 0.05  # small enough that sigma^4 corrections are below the tolerance
    p = p | {"u_eta": torch.full((7,), -1e9, dtype=F64), "u_zeta": torch.full((3,), -1e9, dtype=F64)}
    p["u_eta"][3:] = math.log(sig)
    h = model.output_inputs(p, st, model.regulators_forward(p, st, s))
    theta = model.outputs(h) + 0.01
    z = torch.zeros(5, 1, 3, dtype=F64)
    est, _ = fitness.noisy_log_fitness(p, st, s, theta, tau, z, z)
    var = (sig * torch.sigmoid(-h)) ** 2  # slope of log sigmoid is sigmoid(-h)
    miss = 0.01 + sig**2 / 2 * torch.sigmoid(h) * torch.sigmoid(-h)  # theta minus the mean of x
    ref = (0.5 * torch.log(tau**2 / (tau**2 + var)) - miss**2 / (2 * (tau**2 + var))).sum(1)
    np.testing.assert_allclose(est, ref, atol=1e-6)


def test_noisy_gradient_matches_finite_difference(tiny):
    st, p, s = tiny
    p = p | {"u_eta": torch.full((7,), math.log(0.3), dtype=F64), "u_zeta": torch.full((3,), math.log(0.3), dtype=F64)}
    theta = model.forward(p, st, s) + 0.2
    z = torch.randn(5, 16, 3, dtype=F64, generator=torch.Generator().manual_seed(3))
    f = lambda q: fitness.noisy_log_fitness(q, st, s, theta, 0.6, z, z)[0].mean()
    for name, idx in (("W", (2, 0)), ("u_eta", (1,)), ("u_eta", (5,)), ("u_zeta", (0,)), ("b_bar", (2,))):
        q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
        f(q).backward()
        up, dn = ({k: v.clone() for k, v in p.items()} for _ in range(2))
        up[name][idx] += 1e-5
        dn[name][idx] -= 1e-5
        assert abs(float(q[name].grad[idx]) - float(f(up) - f(dn)) / 2e-5) < 1e-6, name


def test_non_finite_raises():
    with pytest.raises(FloatingPointError):
        fitness.log_fitness(torch.tensor([[float("nan")]]), torch.zeros(1, 1), 1.0)


def test_noise_gains_match_small_noise_estimator(tiny):
    """Gain equals the change of log F per unit variance from a Gauss-Hermite integral."""
    st, p, s = tiny
    theta, tau, sig = model.forward(p, st, s) + torch.tensor([0.9, -0.6, 0.4, -1.1], dtype=F64), 0.5, 0.01
    g = fitness.noise_gains(p, st, s, theta, tau)
    t, w = np.polynomial.hermite.hermgauss(20)
    base = fitness.log_fitness(model.forward(p, st, s), theta, tau)
    for name, node in (("transcription", 0), ("transcription", 2), ("activity", 0), ("activity", 2)):
        total = 0.0
        for tk, wk in zip(t, w):
            d = torch.zeros(5, 1, 3, dtype=F64)
            d[:, 0, node] = math.sqrt(2) * sig * tk
            x = model.regulators_forward(p, st, s, *((d, None) if name == "transcription" else (None, d)))[:, 0]
            lf = fitness.log_fitness(model.outputs(model.output_inputs(p, st, x)), theta, tau)
            total = total + wk / math.sqrt(math.pi) * torch.exp(lf - base)
        want = (torch.log(total) / sig**2).mean()  # d logF / dv at small v
        assert abs(float(g[name][node]) - float(want)) < 1e-2 * max(1, abs(float(want))), (name, node)
    assert torch.isnan(g["activity"][1])  # node 1 does not sense
    u = torch.full((7,), -1e9, dtype=F64)
    u[3 + 2] = math.log(sig)
    z = torch.zeros(5, 1, 3, dtype=F64)
    noisy, _ = fitness.noisy_log_fitness(p | {"u_eta": u, "u_zeta": torch.full((3,), -1e9, dtype=F64)}, st, s, theta, tau, z, z)
    assert abs(float(g["output"][2]) - float(((noisy - base) / sig**2).mean())) < 1e-2 * max(1, abs(float(g["output"][2])))


def test_mean_only_log_fitness(tiny):
    """Equals the noise-free fitness at zero noise, and for output noise its Jensen bound."""
    st, p, s = tiny
    theta = model.forward(p, st, s) + 0.3
    quiet = p | {"u_eta": torch.full((7,), -1e9, dtype=F64), "u_zeta": torch.full((3,), -1e9, dtype=F64)}
    want = float(fitness.log_fitness(model.forward(p, st, s), theta, 0.6).mean())
    assert abs(fitness.mean_only_log_fitness(quiet, st, s, theta, 0.6, 0, S=16) - want) < 1e-4
    loud = dict(quiet)
    loud["u_eta"] = quiet["u_eta"].clone()
    loud["u_eta"][3:] = math.log(0.5)  # output noise only: the mean of x falls (log sigmoid is concave)
    h = model.output_inputs(p, st, model.regulators_forward(p, st, s))
    t, w = np.polynomial.hermite.hermgauss(40)
    mean = sum(wk / math.sqrt(math.pi) * model.outputs(h + math.sqrt(2) * 0.5 * tk) for tk, wk in zip(t, w))
    want = float(fitness.log_fitness(mean, theta, 0.6).mean())
    assert abs(fitness.mean_only_log_fitness(loud, st, s, theta, 0.6, 0, S=16) - want) < 1e-3


# ---- environments ----
def test_environments_nested_and_scaled():
    sig = envs.make_signals(40, 30, 5)
    np.testing.assert_allclose(np.linalg.norm(sig, axis=1), 1)
    x0 = np.full((40, 2000), -5.0)  # far below beta: nothing is clipped
    e = envs.make_environments(sig, x0, 3.0, 0.5, 1.0, 5)
    small = envs.make_environments(sig[:7], x0[:7], 3.0, 0.5, 1.0, 5)
    np.testing.assert_allclose(small.theta, e.theta[:7])  # nested
    np.testing.assert_allclose(envs.make_signals(7, 30, 5), sig[:7])
    assert e.info["clipped_fraction"] == 0
    assert abs(e.info["D_eff"] - e.info["D"]) < 0.15 and e.info["D"] == 3
    assert e.info["kappa"] == pytest.approx(4.5) and abs(e.info["kappa_eff"] - 4.5) < 0.4
    clipped = envs.make_environments(sig, np.full((40, 2000), 2.3), 200.0, 0.5, 1.0, 5)
    assert clipped.theta.max() <= math.log(10) and clipped.info["clipped_fraction"] > 0.3


def test_gp_covariance():
    s = np.array([[1.0, 0.0], [np.cos(0.5), np.sin(0.5)]])
    _, eps = envs.unit_targets(s, 200_000, 0)
    want = math.exp(-((s[0] - s[1]) ** 2).sum() / 0.5)
    assert abs((eps[0] * eps[1]).sum() - want) < 0.01 and abs((eps[0] ** 2).sum() - 1) < 0.01


# ---- gradient descent ----
def test_mode1_clipping_and_mask(tiny):
    st = model.make_structure(tiny_net(), 1, dtype=F64)
    p = model.init_params(st, 0.1)
    s = torch.as_tensor(envs.make_signals(5, 2, 0), dtype=F64)
    theta = model.forward(p, st, s) - torch.linspace(0, 2, 4, dtype=F64)
    q, log = train_gd.train(p, st, s, theta, 0.6, 0.2, 1, 0, max_steps=200, stop_rule=False)
    assert (q["W"][~st.mask] == 0).all() and (st.sign * q["W"] >= 0).all()
    assert log["logF"][-1] > log["logF"][0]
    assert torch.equal(p["W"], model.init_params(st, 0.1)["W"])  # input not modified


def test_plateau_rule():
    pl = train_gd.Plateau(window=10)
    assert not any(pl.add(0.0) for _ in range(19))
    assert pl.add(0.0)
    pl.reset()
    assert not any(pl.add(0.01 * k) for k in range(100))


# ---- SSWM ----
def test_sswm_gains_exact():
    net = network.load_network(ROOT / "data/processed/d1")
    st = model.make_structure(net, 3, dtype=F64)
    p = random_params(st, 4)
    s = torch.as_tensor(envs.make_signals(6, st.n_signals, 0), dtype=F64)
    theta = model.forward(p, st, s) + 0.2 * torch.randn(6, 500, dtype=F64, generator=torch.Generator().manual_seed(5))
    tau = fitness.tau(500)
    run = sswm.SSWM({k: v.clone() for k, v in p.items()}, st, s, theta, tau, 0)
    base = fitness.log_fitness(model.forward(p, st, s), theta, tau)
    # cover every parameter kind, including regulator weights
    reg_w = run.catalogue[(run.catalogue[:, 0] == 0) & (run.catalogue[:, 1] < st.n_reg)][::25]
    rows = torch.cat([reg_w, run.catalogue[run.catalogue[:, 0] > 0][::15], run.propose()[0][:40]])
    size = 0.3 * torch.randn(len(rows), dtype=F64, generator=torch.Generator().manual_seed(6))
    assert set(rows[:, 0].tolist()) == {0, 1, 2, 3}
    env = torch.tensor([1, 4])
    g_all, g_env = run.gains(rows, size), run.gains(rows, size, env)
    for c in range(len(rows)):
        q = {k: v.clone() for k, v in p.items()}
        kind, node, src = rows[c].tolist()
        q[("W", "b", "W_bar", "b_bar")[kind]][(node, src) if kind in (0, 2) else node] += size[c]
        new = fitness.log_fitness(model.forward(q, st, s), theta, tau)
        assert abs(float(new.mean() - base.mean() - g_all[c])) < 1e-12
        assert abs(float((new - base)[env].mean() - g_env[c])) < 1e-12


def test_sswm_run_improves_and_caches_stay_exact():
    net = network.load_network(ROOT / "data/processed/d1")
    st = model.make_structure(net, 3, dtype=F64)
    p = model.init_params(st, 0.7)
    s = torch.as_tensor(envs.make_signals(6, st.n_signals, 0), dtype=F64)
    theta = model.forward(p, st, s) - 0.3
    run = sswm.SSWM(p, st, s, theta, fitness.tau(500), 0)
    f = [run.log_f()] + [run.log_f() for _ in range(60) if run.step()]
    assert all(b > a for a, b in zip(f, f[1:]))
    x, h = run.x.clone(), run.h.clone()
    run.refresh()
    assert torch.allclose(x, run.x, atol=1e-12) and torch.allclose(h, run.h, atol=1e-12)
    assert (p["W"][~st.mask] == 0).all()


def test_sswm_batches_follow_their_own_stream():
    """With batch_gen, step n evaluates mutations on the n-th subset of that stream, whatever the mutations are."""
    net = network.load_network(ROOT / "data/processed/d1")
    st = model.make_structure(net, 3, dtype=F64)
    s = torch.as_tensor(envs.make_signals(12, st.n_signals, 0), dtype=F64)
    theta = model.forward(model.init_params(st, 0.7), st, s) - 0.3
    seen = {}
    for mutation_seed in (0, 1):
        run = sswm.SSWM(model.init_params(st, 0.7), st, s, theta, fitness.tau(500), mutation_seed, batch=4,
                        batch_gen=torch.Generator().manual_seed(123))
        used, gains = [], run.gains
        run.gains = lambda rows, size, env=None: (used.append(env.tolist()), gains(rows, size, env))[1]  # record each subset
        for _ in range(5):
            run.step()
        seen[mutation_seed] = used
    ref = torch.Generator().manual_seed(123)  # what a gradient descent loop with this seed would draw
    expected = [torch.randperm(12, generator=ref)[:4].tolist() for _ in range(5)]
    assert seen[0] == expected and seen[1] == expected


def test_broad_mutation_sizes(tiny):
    """Sizes have a log-uniform scale in the given range; default sizes are unchanged."""
    st, p, s = tiny
    make = lambda **k: sswm.SSWM(p, st, s, model.forward(p, st, s), 0.6, 0, n_candidates=100_000, **k)
    size = make(scale_range=(0.005, 0.5)).propose()[1].abs()
    # median |scale * z| of a log-uniform scale: geometric mean 0.05 times median |z| 0.674
    assert 0.025 < float(size.median()) < 0.045 and float(size.max()) > 0.5
    assert abs(float(make().propose()[1].std()) - 0.05) < 0.001
    with pytest.raises(ValueError):
        make(scale_range=(0.5, 0.005))


# ---- D1 ----
def test_d1_network():
    full = network.load_network(ROOT / "data/processed")
    d1 = network.load_network(ROOT / "data/processed/d1")
    n = d1["nodes"]["kind"].value_counts().to_dict()
    assert n == {"output": 500, "tf": 18, "sigma": 6}
    # edges are exactly the full network's edges among the kept nodes
    keep = set(d1["nodes"]["name"])
    e = full["edges"]
    want = e[e["regulator"].isin(keep) & e["target"].isin(keep)]
    pairs = lambda t: set(zip(t["regulator"], t["target"], t["sign"]))
    assert pairs(want) == pairs(d1["edges"])
    assert set(d1["nodes"][d1["nodes"]["kind"] == "output"]["name"]) <= set(d1["edges"]["target"])


# ---- noisy training ----
def test_train_noisy_small(tiny):
    """Improves the fixed-set fitness, is reproducible, and does not modify its input."""
    st, p, s = tiny
    p = p | {"u_eta": torch.full((7,), math.log(0.01), dtype=F64), "u_zeta": torch.full((3,), math.log(0.01), dtype=F64)}
    theta = model.forward(p, st, s) - 0.5
    run = lambda: train_gd.train_noisy(p, st, s, theta, 0.6, 0.05, 3, 0, S=16, steps=60, eval_every=60)
    (q, log), (q2, _) = run(), run()
    assert log["eval"][-1][1] > log["eval"][0][1] and 0 < log["train_ess_min"] <= 1 + 1e-9
    assert all(torch.equal(q[k], q2[k]) for k in q)
    assert float(p["u_eta"][0]) == math.log(0.01)
    assert len(log["train"]) == 60 and [r[0] for r in log["levels"]] == [0, 60]
    assert all(abs(v - 0.01) < 1e-9 for v in log["levels"][0][1:])  # starting noise level


def test_noise_at_the_limit_can_come_back(tiny):
    """A noise level above the maximum is brought to it and can then fall (no dead gradient)."""
    st, p, s = tiny
    p = p | {"u_eta": torch.full((7,), math.log(50.0), dtype=F64), "u_zeta": torch.full((3,), math.log(50.0), dtype=F64)}
    theta = model.forward(p, st, s)  # perfect without noise, so noise is harmful
    q, _ = train_gd.train_noisy(p, st, s, theta, 0.6, 0.05, 3, 0, S=16, steps=40, optimizer="adam", eval_every=40)
    assert float(q["u_eta"].max()) <= math.log(10) and float(q["u_eta"][3:].max()) < math.log(9)


def test_noisy_eval_schedule(tiny):
    """Every 10 steps up to 500, then every 100, and at the end."""
    st, p, s = tiny
    p = p | {"u_eta": torch.full((7,), math.log(0.01), dtype=F64), "u_zeta": torch.full((3,), math.log(0.01), dtype=F64)}
    theta = model.forward(p, st, s) - 0.5
    _, log = train_gd.train_noisy(p, st, s, theta, 0.6, 0.01, 3, 0, S=4, steps=650)
    assert [r[0] for r in log["eval"]] == list(range(0, 500, 10)) + [500, 600, 650]


def test_evaluate_noisy_matches_estimator(tiny):
    """Chunked evaluation equals one direct call on the same draws."""
    st, p, s = tiny
    p = p | {"u_eta": torch.full((7,), math.log(0.3), dtype=F64), "u_zeta": torch.full((3,), math.log(0.3), dtype=F64)}
    theta = model.forward(p, st, s) + 0.2
    gen = torch.Generator().manual_seed(train_gd.EVAL_NOISE_OFFSET)
    z = [[torch.randn(5, 32, 3, generator=gen, dtype=F64) for _ in range(2)] for _ in range(2)]
    ze, zz = (torch.cat([z[0][k], z[1][k]], 1) for k in (0, 1))
    want = fitness.noisy_log_fitness(p, st, s, theta, 0.6, ze, zz)[0].mean()
    got, _ = train_gd.evaluate_noisy(p, st, s, theta, 0.6, 0, S_eval=64, chunk=32)
    assert abs(got - float(want)) < 1e-12
