"""Tests for run configuration, logging and execution."""

import csv
import json

import numpy as np
import pytest
import torch
import yaml

from grnnn import model, network, runs, train_gd

BASE = {"deliverable": "D1", "owner": "Robert", "network": "d1", "mode": 3, "method": "sgd", "K": 4,
        "delta_over_tau": 2, "gamma": 0.5, "env_seed": 0, "lr": 0.1, "max_steps": 30, "snapshots": "fine",
        "stop_rule": False, "device": "cpu"}


def test_config_checks():
    c = runs.check_config(BASE)
    assert c["batch"] == 16 and c["c"] == 0.7
    for bad in ({"K": "4"}, {"mode": 4}, {"nope": 1}, {"lr": None}, {"method": "sswm", "noise": True}, {"stop_rule": 1}):
        with pytest.raises(ValueError):
            runs.check_config(BASE | bad)
    missing = dict(BASE)
    del missing["K"]
    with pytest.raises(ValueError):
        runs.check_config(missing)


def test_hash_ignores_owner_and_device_only():
    h = lambda **k: runs.config_hash(runs.check_config(BASE | k))
    assert h() == h(owner="Sam") == h(device="auto")
    assert h() != h(K=5) != h(gamma=0.25)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_gradient_run_outputs(tmp_path):
    d = runs.run(BASE, 100, tmp_path)
    s = rows(d / "scalars.csv")
    assert [int(r["step"]) for r in s] == list(range(30))
    v = np.array([float(r["log_f"]) for r in s])
    np.testing.assert_allclose([float(r["running_min"]) for r in s], np.minimum.accumulate(v))
    np.testing.assert_allclose([float(r["progress"]) for r in s], 1 - v / v[0], atol=1e-5)
    assert len(rows(d / "structure.csv")) == 3 and float(rows(d / "structure.csv")[0]["dist_W"]) == 0
    m = json.loads((d / "manifest.json").read_text())
    # a commit hash (40 characters), or the explicit marker of a copy without git history
    assert m["status"] == "finished" and (len(m["git"]["commit"]) == 40 or m["git"]["commit"] == "not a git repository")
    assert "result.json" in m["checksums"]
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["seed"] == 100 and d.name == f"{runs.config_hash(runs.check_config(BASE))}_seed100"
    with pytest.raises(FileExistsError):  # finished runs are never overwritten
        runs.run(BASE, 100, tmp_path)
    assert (d / "snapshots" / "start.npz").exists() and (d / "snapshots" / "end.npz").exists()


def test_run_matches_trainer_and_snapshot_round_trip(tmp_path):
    cfg = runs.check_config(BASE)
    d = runs.run(BASE, 0, tmp_path)
    st, p, s, theta, tau, _ = runs.make_run(cfg, 0)
    final, log = train_gd.train(p, st, s, theta, tau, 0.1, 3, 0, batch=16, max_steps=30, stop_rule=False)
    q = runs.load_snapshot(d / "snapshots" / "end.npz", st)
    assert all(torch.equal(q[k], final[k]) for k in final)
    assert json.loads((d / "result.json").read_text())["final_log_f"] == log["final"]


def test_repeats_share_environments_but_not_start(tmp_path):
    cfg = runs.check_config(BASE | {"init_perturb": 0.01})
    (st, p, s, th, *_), (_, p2, s2, th2, *_) = (runs.make_run(cfg, k) for k in (0, 100))
    assert torch.equal(s, s2) and torch.equal(th, th2) and not torch.equal(p["W"], p2["W"])
    assert ((p["W"] != 0) == (st.sign != 0)).all()  # new edges stay at zero
    assert float(((p["W"] - 0.7 * st.sign)[st.sign != 0]).std()) == pytest.approx(0.007, rel=0.1)


def test_sswm_run(tmp_path):
    d = runs.run(BASE | {"method": "sswm", "batch": None, "max_steps": 40}, 0, tmp_path)
    v = [float(r["log_f"]) for r in rows(d / "scalars.csv")]
    assert len(v) == 41 and all(b > a for a, b in zip(v, v[1:]))  # every fixation helps
    assert json.loads((d / "result.json").read_text())["reason"] == "max_fixations"


def test_noisy_run(tmp_path, monkeypatch):
    monkeypatch.setattr(train_gd, "evaluate_noisy", lambda *a, **k: (-1.0, 1.0))  # the estimator is tested elsewhere
    d = runs.run(BASE | {"deliverable": "D3", "method": "adam", "noise": True, "lr": 0.001, "K": 2, "max_steps": 12}, 0, tmp_path)
    assert len(rows(d / "training.csv")) == 12
    assert [int(r["step"]) for r in rows(d / "structure.csv")] == [0, 10, 12]
    st, *_ = runs.make_run(runs.check_config(BASE), 0)
    assert "u_eta" in runs.load_snapshot(d / "snapshots" / "end.npz", st)


def test_failed_run_is_recorded(tmp_path):
    with pytest.raises(FloatingPointError):
        runs.run(BASE | {"lr": 1e6}, 0, tmp_path)
    m = json.loads(next(tmp_path.glob("*/manifest.json")).read_text())
    assert m["status"] == "failed" and "FloatingPointError" in m["error"]


def test_snapshot_schedule():
    s = runs.Snapshots("fine", 1000)
    assert s.due(0, 0.0) == ["start"] and "p0.10" in s.due(1, 0.12) and s.due(1, 0.12) == []
    assert runs.Snapshots("minimal", 1000).due(50, 0.8) == ["p0.25", "p0.50", "p0.75"]


def test_env_blocks_do_not_change_evaluation():
    net = network.load_network(runs.ROOT / "data/processed/d1")
    st = model.make_structure(net, 3, dtype=torch.float64)
    p = model.init_params(st, 0.7, noise=True)
    s = torch.as_tensor(np.random.default_rng(0).standard_normal((5, st.n_signals)))
    theta = model.forward(p, st, s) + 0.1
    a, b = (train_gd.evaluate_noisy(p, st, s, theta, 6.7, 0, S_eval=8, chunk=8, env_block=k)[0] for k in (2, 16))
    assert abs(a - b) < 1e-12
