"""Run configuration, logging and execution (SPEC sections 9 and 11).

One run = one YAML config plus a seed. Output folder: runs/<config-hash>_seed<seed>/ with
  config.yaml     exact settings (including the seed)
  manifest.json   owner, git commit, status, timings, checksums of all other files
  scalars.csv     step, log_f, running_min, progress (every step, fixation or evaluation)
  structure.csv   slower quantities, every few steps (see STRUCTURE_EVERY)
  result.json     final log F, why the run stopped, environment displacements (D, kappa, ...)
  snapshots/      parameters at chosen times (.npz; weights stored only where allowed)
A folder whose manifest says "finished" is never overwritten.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import envs, fitness, model, network, sswm, train_gd

ROOT = Path(__file__).resolve().parents[2]
INIT_OFFSET = 3  # random stream, CLAUDE.md
STRUCTURE_EVERY = {"sgd": 10, "adam": 10, "sswm": 100}  # steps or fixations

# name -> (allowed types, default); no default (...) means required
FIELDS = {
    "deliverable": (str, ...), "owner": (str, ...), "network": (str, ...), "mode": (int, ...),
    "method": (str, ...), "K": (int, ...), "delta_over_tau": ((int, float), ...), "gamma": ((int, float), ...),
    "env_seed": (int, ...), "c": ((int, float), 0.7), "lr": ((int, float, type(None)), None),
    "batch": ((int, type(None)), 16), "max_steps": (int, 20000), "stop_rule": (bool, True),
    "target": ((int, float, type(None)), None), "sigma_m": ((int, float), 0.05), "noise": (bool, False),
    "rho": ((int, float), 1.0), "init_perturb": ((int, float), 0.0), "snapshots": (str, "progress"),
    "device": (str, "auto"),
}


def check_config(cfg: dict) -> dict:
    """Return cfg with defaults filled in; ValueError on unknown, missing or invalid fields.

    K environments come from env_seed, so repeats (different seeds) share environments.
    batch: environments per step, None = all. method: 'sgd', 'adam' or 'sswm'.
    snapshots: 'fine' (every 0.05 of p), 'progress' (p = 0.25, 0.5, 0.75, 0.9), both plus about
    20 log-spaced times; or 'minimal' (start, the four p values, end).
    """
    unknown = set(cfg) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown config fields {sorted(unknown)}")
    out = {}
    for name, (types, default) in FIELDS.items():
        if name not in cfg and default is ...:
            raise ValueError(f"config field {name} is missing")
        out[name] = cfg.get(name, default)
        if not isinstance(out[name], types) or (types is not bool and isinstance(out[name], bool) and types is not bool):
            raise ValueError(f"config field {name} has the wrong type: {out[name]!r}")
    for name, allowed in (("network", ("full", "d1")), ("mode", (1, 2, 3)), ("method", ("sgd", "adam", "sswm")),
                          ("snapshots", ("fine", "progress", "minimal")), ("deliverable", ("D1", "D2", "D3", "D4")),
                          ("device", ("auto", "cpu", "cuda"))):
        if out[name] not in allowed:
            raise ValueError(f"config field {name} must be one of {allowed}, got {out[name]!r}")
    if out["method"] == "sswm" and out["noise"]:
        raise ValueError("SSWM runs are noise-free")
    if out["method"] != "sswm" and out["lr"] is None:
        raise ValueError("gradient runs need lr")
    return out


def config_hash(cfg: dict) -> str:
    """10-character hash of a checked config (owner and device do not define the run)."""
    core = {k: v for k, v in cfg.items() if k not in ("owner", "device")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:10]


def git_state() -> dict:
    """Current commit and whether tracked files have uncommitted changes."""
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain", "-uno"))}
    except (subprocess.CalledProcessError, FileNotFoundError):
        # a copy of the code without git history (for example the folder that is handed in): recorded as such
        return {"commit": "not a git repository", "uncommitted_changes": False}


def structure_row(p, p0, st, mode) -> dict:
    """Slow scalars: distances from initialization by parameter type, sign flips, weights held at zero.

    sign_flips: RegulonDB edges whose sign differs from the initial one. held_at_zero: in mode 1,
    RegulonDB edges and sensor links at exactly zero.
    """
    with torch.no_grad():
        row = {f"dist_{k}": float((p[k] - p0[k]).norm()) for k in ("W", "b", "W_bar", "b_bar")}
        row["sign_flips"] = int((torch.sign(p["W"]) * st.sign < 0).sum() + (torch.sign(p["W_bar"]) * st.sensor_sign < 0).sum())
        zero = ((p["W"] == 0) & (st.sign != 0)).sum() + ((p["W_bar"] == 0) & (st.sensor_sign != 0)).sum()
        row["held_at_zero"] = int(zero) if mode == 1 else 0
    return row


class RunLogger:
    """Writes one run's folder. Use start, scalar/structure/snapshot, finish."""

    def __init__(self, cfg: dict, seed: int, root: Path):
        self.cfg, self.seed = cfg, seed
        self.dir = Path(root) / f"{config_hash(cfg)}_seed{seed}"
        if self.finished():
            raise FileExistsError(f"{self.dir} already holds a finished run")
        (self.dir / "snapshots").mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(cfg | {"seed": seed}, sort_keys=True))
        self.t0, self.min, self.start_value, self.n_rows = time.time(), float("inf"), None, 0
        self.manifest = {"owner": cfg["owner"], "deliverable": cfg["deliverable"], "seed": seed, "git": git_state(),
                         "status": "running", "torch": torch.__version__}
        self._write_manifest()
        self._files = {n: open(self.dir / n, "w", newline="") for n in ("scalars.csv", "structure.csv")}
        self._csv = {n: csv.writer(f) for n, f in self._files.items()}
        self._csv["scalars.csv"].writerow(["step", "log_f", "running_min", "progress"])
        self._structure_header = None

    def finished(self) -> bool:
        """Whether this folder already holds a finished run."""
        f = self.dir / "manifest.json"
        return f.exists() and json.loads(f.read_text())["status"] == "finished"

    def _write_manifest(self):
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest, indent=1) + "\n")

    def progress(self, value: float) -> float:
        """p = 1 - log F / initial log F (SPEC section 3)."""
        if self.start_value is None:
            self.start_value = value
        return 1 - value / self.start_value

    def scalar(self, step: int, value: float) -> float:
        """Log one value of mean log F; returns progress p."""
        self.min = min(self.min, value)
        prog = self.progress(value)
        self._csv["scalars.csv"].writerow([step, repr(value), repr(self.min), f"{prog:.6f}"])
        self.n_rows += 1
        if self.n_rows % 1000 == 0:
            self._files["scalars.csv"].flush()
        return prog

    def structure(self, step: int, row: dict) -> None:
        """Log slow scalars (all rows must have the same keys)."""
        if self._structure_header is None:
            self._structure_header = list(row)
            self._csv["structure.csv"].writerow(["step", *self._structure_header])
        self._csv["structure.csv"].writerow([step, *(row[k] for k in self._structure_header)])
        self._files["structure.csv"].flush()

    def snapshot(self, label: str, step: int, p: dict, st) -> None:
        """Save parameters; W and W_bar only at allowed positions (masks come from the network)."""
        a = {k: (v[st.mask] if k == "W" else v[st.sensor_mask] if k == "W_bar" else v).detach().cpu().numpy() for k, v in p.items()}
        np.savez_compressed(self.dir / "snapshots" / f"{label}.npz", step=step, **a)

    def finish(self, result: dict) -> None:
        """Close files, write result.json and the final manifest with checksums."""
        for f in self._files.values():
            f.close()
        (self.dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        sums = {str(f.relative_to(self.dir)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(self.dir.rglob("*")) if f.is_file() and f.name != "manifest.json"}
        self.manifest |= {"status": "finished", "seconds": time.time() - self.t0, "checksums": sums}
        self._write_manifest()

    def fail(self, error: BaseException) -> None:
        """Record a failed run; partial files are kept."""
        for f in self._files.values():
            f.close()
        self.manifest |= {"status": "failed", "error": f"{type(error).__name__}: {error}"[:500], "seconds": time.time() - self.t0}
        self._write_manifest()


def load_snapshot(path: Path, st) -> dict:
    """Rebuild full parameter tensors from a snapshot (inverse of RunLogger.snapshot)."""
    z = np.load(path)
    p = {}
    for k in z.files:
        if k == "step":
            continue
        t = torch.as_tensor(z[k], device=st.sign.device)
        if k in ("W", "W_bar"):
            mask = st.mask if k == "W" else st.sensor_mask
            full = torch.zeros(mask.shape, dtype=t.dtype, device=mask.device)
            full[mask] = t
            t = full
        p[k] = t
    return p


class Snapshots:
    """Decides when to save snapshots (SPEC section 9, Logging)."""

    def __init__(self, policy: str, max_steps: int):
        self.marks = list(np.arange(1, 20) * 0.05) if policy == "fine" else [0.25, 0.5, 0.75, 0.9]
        self.times = set() if policy == "minimal" else set(np.unique(np.geomspace(1, max(max_steps, 2), 20).astype(int)).tolist())

    def due(self, step: int, prog: float) -> list:
        """Labels of the snapshots to save now."""
        labels = [f"p{m:.2f}" for m in self.marks if prog >= m]
        self.marks = [m for m in self.marks if prog < m]
        if step == 0:
            labels.append("start")
        if step in self.times:
            self.times.discard(step)
            labels.append(f"step{step}")
        return labels


def make_run(cfg: dict, seed: int):
    """Network, initial parameters and environments for a checked config.

    Returns (st, p, s, theta, tau, info, mode dtype). Initial parameters: sign x c; with
    init_perturb f, initially nonzero weights get N(0, (f c)^2) added (stream offset 3), so
    repeats of gradient descent differ; new mode 3 edges stay at 0.
    """
    sswm_run = cfg["method"] == "sswm"
    device = cfg["device"] if cfg["device"] != "auto" else "cpu" if sswm_run or not torch.cuda.is_available() else "cuda"
    dtype = torch.float64 if sswm_run else torch.float32
    net = network.load_network(ROOT / "data/processed" / ("d1" if cfg["network"] == "d1" else ""))
    st = model.make_structure(net, cfg["mode"], device, dtype)
    base = model.init_params(st, cfg["c"])
    sig = envs.make_signals(cfg["K"], st.n_signals, cfg["env_seed"])
    s = torch.as_tensor(sig, device=device, dtype=dtype)
    with torch.no_grad():  # targets are defined from the unperturbed untrained network
        x0 = model.forward(base, st, s).double().cpu().numpy()
    tau = fitness.tau(st.n_out)
    e = envs.make_environments(sig, x0, cfg["delta_over_tau"] * tau, cfg["gamma"], tau, cfg["env_seed"])
    p = model.init_params(st, cfg["c"], noise=cfg["noise"])
    if cfg["init_perturb"] > 0:
        gen = torch.Generator().manual_seed(seed + INIT_OFFSET)
        for k in ("W", "W_bar"):
            z = torch.randn(p[k].shape, generator=gen, dtype=torch.float64).to(device=device, dtype=dtype)
            p[k] = p[k] + cfg["init_perturb"] * cfg["c"] * z * (p[k] != 0)
    return st, p, s, torch.as_tensor(e.theta, device=device, dtype=dtype), tau, e.info


def run(cfg: dict, seed: int, root: Path = ROOT / "runs") -> Path:
    """Execute one run and write its folder. Returns the folder. Errors are recorded, then raised."""
    cfg = check_config(cfg)
    log = RunLogger(cfg, seed, root)
    try:
        st, p, s, theta, tau, info = make_run(cfg, seed)
        p0 = {k: v.clone() for k, v in p.items()}
        every, snaps = STRUCTURE_EVERY[cfg["method"]], Snapshots(cfg["snapshots"], cfg["max_steps"])

        def record(step, value, q):
            """Scalars every step; structure and snapshots when due."""
            prog = log.scalar(step, value)
            if step % every == 0:
                with torch.no_grad():
                    lf = fitness.log_fitness(model.forward(q, st, s), theta, tau)
                log.structure(step, structure_row(q, p0, st, cfg["mode"]) | {"n_fit": int((lf > -0.5).sum())})
            for label in snaps.due(step, prog):
                log.snapshot(label, step, q, st)

        result = {"info": info}
        if cfg["method"] == "sswm":
            final, extra = _run_sswm(cfg, seed, st, p, s, theta, tau, record)
        elif cfg["noise"]:
            final, extra = _run_noisy(cfg, seed, st, p, s, theta, tau, log, snaps, p0)
        else:
            # stop_rule and target are SPEC section 8; batch None = all environments
            final, tl = train_gd.train(p, st, s, theta, tau, cfg["lr"], cfg["mode"], seed, batch=cfg["batch"] or cfg["K"],
                                       max_steps=cfg["max_steps"], optimizer=cfg["method"], stop_rule=cfg["stop_rule"],
                                       target=cfg["target"], callback=record)
            extra = {"final_log_f": tl["final"], "reason": tl["reason"], "plateaus": tl["plateaus"], "steps": len(tl["logF"])}
        log.snapshot("end", extra["steps"], final, st)
        log.finish(result | extra | {"running_min": log.min})
        return log.dir
    except BaseException as err:
        log.fail(err)
        raise


def _run_sswm(cfg, seed, st, p, s, theta, tau, record):
    """SSWM at fixed mutation size, stopped at max_steps fixations (SPEC section 8)."""
    state = sswm.SSWM(p, st, s, theta, tau, seed, cfg["sigma_m"], batch=cfg["batch"])
    fixed, idle, reason = 0, 0, "max_fixations"
    record(0, state.log_f(), state.p)
    while fixed < cfg["max_steps"]:
        if state.step():
            fixed, idle = fixed + 1, 0
            record(fixed, state.log_f(), state.p)
        else:
            idle += 1
            if idle >= 1000:  # 1000 consecutive steps without a beneficial candidate
                reason = "no_beneficial"
                break
    return state.p, {"final_log_f": state.log_f(), "reason": reason, "steps": fixed}


def _run_noisy(cfg, seed, st, p, s, theta, tau, log, snaps, p0):
    """Gradient descent with evolvable noise (D3); scalars at the fixed-set evaluations."""

    def on_eval(step, value, ess, q):
        prog = log.scalar(step, value)
        log.structure(step, structure_row(q, p0, st, cfg["mode"]) | {
            "ess_fraction": ess,
            "noise_transcription": train_gd.mean_level(q["u_eta"][: st.n_reg]),
            "noise_activity": train_gd.mean_level(q["u_zeta"][st.senses]),
            "noise_output": train_gd.mean_level(q["u_eta"][st.n_reg:])})
        for label in snaps.due(step, prog):
            log.snapshot(label, step, q, st)

    path = log.dir / "training.csv"  # every step: training estimate and noise levels
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_log_f", "noise_transcription", "noise_activity", "noise_output"])

        def callback(step, value, q):
            w.writerow([step, repr(value), *(train_gd.mean_level(u) for u in
                                             (q["u_eta"][: st.n_reg], q["u_zeta"][st.senses], q["u_eta"][st.n_reg:]))])

        final, tl = train_gd.train_noisy(p, st, s, theta, tau, cfg["lr"], cfg["mode"], seed, rho=cfg["rho"],
                                         batch=cfg["batch"] or cfg["K"], steps=cfg["max_steps"], optimizer=cfg["method"],
                                         callback=callback, on_eval=on_eval)
    return final, {"final_log_f": tl["eval"][-1][1], "reason": "max_steps", "steps": cfg["max_steps"],
                   "train_ess_min": tl["train_ess_min"]}
