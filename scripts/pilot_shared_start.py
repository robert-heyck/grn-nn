"""D2/D3 summaries with the dense students that start from exactly the sparse student's start (see docs/PILOT_LOG.md).

The main grid (tags c..g, seeds 100..500) trained the dense student from its own random start. Tags c2..g2 repeat every dense
run from the sparse student's start (pilot_teacher.py d23 --dense_start sparse: same weights on the E. coli edges, zero on
all other edges). This script takes the sparse runs from c..g and the dense runs from c2..g2, reuses the references and
predictions already computed from the teacher alone (pilot_theory.py, pilot_followup.py; they do not depend on the
students), and writes results/summaries/pilot_teacher_shared_start.json:
  "d2":      per (c, alpha): final log F without evolvable noise of the sparse and dense student per seed, and the gap.
  "theory":  the rows of pilot_teacher_theory.json with the dense student's values replaced (None where not yet run).
  "d3c":     per (c, seed) at alpha = 1: gain from evolvable noise of each wiring, with the predictions.
  "compare": per run: final log F of the dense student from the old (random) and the new (shared) start.
Conditions whose new dense runs do not exist yet are left out. Run from the repository root.
"""
import json, os
import numpy as np

SUM = "results/summaries/"
TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}  # seed -> tag of the main grid; the new dense runs are tag + "2"


def load(tag):
    """Runs of one tag as a dict (empty if the file does not exist)."""
    f = SUM + f"pilot_teacher_d23_{tag}.json"
    return json.load(open(f)) if os.path.exists(f) else {}


old = {s: load(t) for s, t in TAGS.items()}
new = {s: load(t + "2") for s, t in TAGS.items()}


def final(runs, wiring, c, alpha, noise):
    """Final log F (256 new environments) of one run, or None if it does not exist."""
    r = runs.get(f"{wiring}|c{c}|a{alpha}|noise{noise}")
    return None if r is None else r["final"]


def gain(runs, wiring, c, alpha):
    """Gain in log F from evolvable noise: run with noise minus run without, or None if either is missing."""
    a, b = final(runs, wiring, c, alpha, 1), final(runs, wiring, c, alpha, 0)
    return None if a is None or b is None else a - b


ms = lambda v: f"{np.mean(v):+7.2f} ± {np.std(v, ddof=1):4.2f} (n={len(v)})" if len(v) > 1 else (f"{v[0]:+7.2f} (n=1)" if len(v) else "      -")
out = {"d2": [], "compare": []}

# ---- old against new dense start
for s in TAGS:
    for k, r in sorted(new[s].items()):
        if k in old[s]:
            out["compare"].append({"seed": s, "run": k, "old": old[s][k]["final"], "new": r["final"]})
for noise in (0, 1):
    d = [x["new"] - x["old"] for x in out["compare"] if x["run"].endswith(f"noise{noise}")]
    if d:
        print(f"dense student, new start minus old start, {'with' if noise else 'without'} evolvable noise: {ms(d)}, range {min(d):+.2f} to {max(d):+.2f}")

# ---- D2: without evolvable noise
print("\nD2 (no evolvable noise): final log F, mean ± sd over seeds; gap = dense - sparse per seed")
for c in (0.0, 0.35, 0.7, 0.9):
    for alpha in (0.0, 0.5, 1.0, 2.0):
        seeds = [s for s in TAGS if final(old[s], "sparse", c, alpha, 0) is not None and final(new[s], "dense", c, alpha, 0) is not None]
        if not seeds:
            continue
        sp, de = [final(old[s], "sparse", c, alpha, 0) for s in seeds], [final(new[s], "dense", c, alpha, 0) for s in seeds]
        was = [final(old[s], "dense", c, alpha, 0) for s in seeds]
        out["d2"].append({"c": c, "alpha": alpha, "seeds": seeds, "sparse": sp, "dense": de, "gap": [y - x for x, y in zip(sp, de)], "old_dense": was})
        print(f"  c {c:4} alpha {alpha:3}: sparse {ms(sp)}  dense {ms(de)}  gap {ms(out['d2'][-1]['gap'])}  (gap with the old dense start {ms([y - x for x, y in zip(sp, was)])})")

# ---- references and predictions, with the dense values replaced
theory = json.load(open(SUM + "pilot_teacher_theory.json"))["rows"]
for t in theory:
    if "tau2" in t:
        continue  # tolerance arm: sparse student only
    t["dense"], t["gain_dense"] = final(new[t["seed"]], "dense", t["c"], t["alpha"], 0), gain(new[t["seed"]], "dense", t["c"], t["alpha"])
    t.pop("cls_dense", None)
out["theory"] = theory

# ---- D3 against the correlation, alpha = 1
out["d3c"] = []
for r in json.load(open(SUM + "pilot_teacher_followup.json"))["d3c"]:
    g = gain(new[r["seed"]], "dense", r["c"], 1.0)
    if g is not None:
        out["d3c"].append({"c": r["c"], "seed": r["seed"], "gain_sparse": r["gain_sparse"], "gain_dense": g, "old_gain_dense": r["gain_dense"],
                           "pred_sparse": r["pred_sparse"], "pred_dense": r["pred_dense"]})
if out["d3c"]:
    print("\nD3 (alpha = 1): gain in log F from evolvable noise, mean ± sd over seeds")
    for c in sorted({r["c"] for r in out["d3c"]}):
        v = [r for r in out["d3c"] if r["c"] == c]
        k = lambda name: [r[name] for r in v]
        print(f"  c {c:4}: sparse {ms(k('gain_sparse'))} (predicted {np.mean(k('pred_sparse')):5.2f})  dense {ms(k('gain_dense'))} (predicted {np.mean(k('pred_dense')):5.2f}; old start {np.mean(k('old_gain_dense')):5.2f})"
              f"  sparse - dense {ms([a - b for a, b in zip(k('gain_sparse'), k('gain_dense'))])}")
pts = [(t[p], t[f"gain_{w}"]) for t in theory if "tau2" not in t for w, p in (("sparse", "pred_shrink"), ("dense", "pred_pool")) if t.get(f"gain_{w}") is not None]
if pts:
    x, y = np.array(pts).T
    print(f"\npredicted against simulated gain, {len(pts)} runs: correlation {np.corrcoef(x, y)[0, 1]:.2f}")
json.dump(out, open(SUM + "pilot_teacher_shared_start.json", "w"))
print("\nnew dense runs per seed:", {s: len(d) for s, d in new.items()})
