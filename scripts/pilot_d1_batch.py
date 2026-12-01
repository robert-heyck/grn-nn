"""D1 batch arm (teacher seed 100; see docs/PILOT_LOG.md): {gradient descent, SSWM} x {all environments, random 16 per step}.

Reads the raw D1 runs in runs/pilot_teacher/d1/ (tags x_*, ms*, bx_*, bx96_*), prints per-class summaries and the mean weight
correlation between final networks for the pairings of interest, and writes results/summaries/pilot_teacher_d1_batch.json.
Run from the repository root.

Run keys: method|K<K>|init<start>[|rep<mutation or mini-batch stream>][|sm<mutation size>][|full or |b<subset size>][|brep<subset stream>].
For SSWM on subsets, the subsets of step n are those of the gradient descent run with the same start and mini-batch stream
(gradient descent: stream = rep; SSWM: stream = brep, 0 if absent).
"""
import glob, itertools, json, math
import numpy as np

D1 = "runs/pilot_teacher/d1/pilot_teacher_d1_"
N_OUT = 500


def parse(key):
    """Run key -> dict(method, K, start, rep, sm (SSWM mutation size), batch ('all' or 16), stream (subset stream))."""
    p = key.split("|")
    get = lambda pre, default: next((x[len(pre):] for x in p[3:] if x.startswith(pre) and x[len(pre):].replace(".", "").isdigit()), default)
    method, rep, brep = p[0], int(get("rep", 0)), int(get("brep", 0))
    if method == "gd":
        batch, stream, sm = ("all" if "full" in p else 16), (None if "full" in p else rep), None
    else:
        b = next((int(x[1:]) for x in p[3:] if x[0] == "b" and x[1:].isdigit()), None)
        batch, stream, sm = (b or "all"), (brep if b else None), float(get("sm", 0.05))
    return dict(method=method, K=int(p[1][1:]), start=int(p[2][4:]), rep=rep, sm=sm, batch=batch, stream=stream)


runs = {}
for f in sorted(glob.glob(D1 + "x_*.json") + glob.glob(D1 + "ms*.json") + glob.glob(D1 + "bx*.json")):
    if not f.endswith(".teacher.json"):
        runs |= json.load(open(f))
info = {k: parse(k) for k in runs}
W = {k: np.array(v["W"]) for k, v in runs.items()}
H = {k: np.array(v["held_out"]) for k, v in runs.items()}
out = {}


def label(i):
    """Class name of a run: method, environments per step and (SSWM) mutation size."""
    return f"gradient descent, {i['batch']} per step" if i["method"] == "gd" else f"SSWM {i['sm']:g}, {i['batch']} per step"


def pairs(A, B, cond=lambda a, b: True):
    """(weight correlation, output difference in tau_g) of every pair (a in A, b in B) from the same start that meets cond."""
    same_set = A is B
    it = itertools.combinations(A, 2) if same_set else itertools.product(A, B)
    res = []
    for a, b in it:
        if a != b and info[a]["start"] == info[b]["start"] and cond(info[a], info[b]):
            tau_g = runs[a]["tau"] / math.sqrt(N_OUT)
            res.append((float(np.corrcoef(W[a], W[b])[0, 1]), float(np.sqrt(((H[a] - H[b]) ** 2).mean()) / tau_g)))
    return res


def show(name, v, store):
    """Print one pairing (mean over pairs, range, number of pairs) and keep its values."""
    store[name] = v
    if v:
        c = [x[0] for x in v]
        print(f"    {name:78s} {np.mean(c):.2f}  ({min(c):.2f}-{max(c):.2f}, {len(v)} pairs)   output difference {np.mean([x[1] for x in v]):.2f}")


for K in (24, 96):
    ks = [k for k in runs if info[k]["K"] == K]
    cls = {}
    for k in ks:
        cls.setdefault(label(info[k]), []).append(k)
    if not any(info[k]["method"] == "sswm" and info[k]["batch"] != "all" for k in ks):
        continue
    print(f"\n=== teacher seed 100, K = {K} training environments ===")
    print(f"  {'class':38s} {'runs':>4} {'reached -0.3':>12} {'steps':>8} {'train':>6} {'held-out':>8} {'sum|W|':>7}")
    summary = {}
    for name in sorted(cls):
        v = cls[name]
        row = dict(n=len(v), reached=int(sum(runs[k]["train"] > -0.31 for k in v)), steps=float(np.mean([runs[k]["curve"][-1][0] for k in v])),
                   train=float(np.mean([runs[k]["train"] for k in v])), held=float(np.mean([runs[k]["held"] for k in v])), sumW=float(np.mean([np.abs(W[k]).sum() for k in v])))
        summary[name] = row
        print(f"  {name:38s} {row['n']:4} {row['reached']:12} {row['steps']:8.0f} {row['train']:6.2f} {row['held']:8.2f} {row['sumW']:7.0f}")
    gd16, gdall = cls.get("gradient descent, 16 per step", []), cls.get("gradient descent, all per step", [])
    store = {}
    print("  Weight correlation of two final networks from the same start (mean, range, pairs):")
    show("gradient descent 16: two runs, different subsets", pairs(gd16, gd16), store)
    show("gradient descent 16 vs gradient descent all", pairs(gd16, gdall), store)
    for sm in sorted({info[k]["sm"] for k in ks if info[k]["method"] == "sswm" and info[k]["batch"] != "all"}, reverse=True):
        s16, sall = cls.get(f"SSWM {sm:g}, 16 per step", []), cls.get(f"SSWM {sm:g}, all per step", [])
        print(f"   mutation size {sm:g}:")
        show(f"SSWM {sm:g} all: two runs, different mutations", pairs(sall, sall), store)
        show(f"SSWM {sm:g} 16: two runs, same subsets, different mutations", pairs(s16, s16, lambda a, b: a["stream"] == b["stream"] and a["rep"] != b["rep"]), store)
        show(f"SSWM {sm:g} 16: two runs, same mutation stream, different subsets", pairs(s16, s16, lambda a, b: a["stream"] != b["stream"] and a["rep"] == b["rep"]), store)
        show(f"SSWM {sm:g} 16 vs SSWM {sm:g} all", pairs(s16, sall), store)
        show(f"SSWM {sm:g} 16 vs gradient descent 16 with the same subsets", pairs(s16, gd16, lambda a, b: a["stream"] == b["stream"]), store)
        show(f"SSWM {sm:g} 16 vs gradient descent 16 with other subsets", pairs(s16, gd16, lambda a, b: a["stream"] != b["stream"]), store)
        show(f"SSWM {sm:g} 16 vs gradient descent all", pairs(s16, gdall), store)
        show(f"SSWM {sm:g} all vs gradient descent 16", pairs(sall, gd16), store)
        show(f"SSWM {sm:g} all vs gradient descent all", pairs(sall, gdall), store)
    out[str(K)] = {"classes": summary, "pairs": store}
json.dump(out, open("results/summaries/pilot_teacher_d1_batch.json", "w"))
