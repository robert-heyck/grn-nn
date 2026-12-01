"""Follow-up checks of the teacher-design pilots (third night, 2026-11-26/27; see docs/PILOT_LOG.md). Run from the repository root.

Sections (each prints a table and stores its numbers in results/summaries/pilot_teacher_followup.json):
  draws:   64 noise draws per training step at alpha = 2 and at tau^2 = 0.5, where simulated gains fell short of theory.
  groups:  correlated groups of 2 and 10 signals instead of 5 (c = 0.7, alpha = 1), with the references computed from the teacher.
  long:    12,000 training steps instead of 4,000 (seed 100).
  d3c:     gain from evolvable noise against the correlation c (0, 0.35, 0.7, 0.9) at alpha = 1, with the predictions.
  mutation: D1, SSWM mutation size 0.1, 0.05, 0.025, 0.0125 (teacher seed 100, K = 24).
Sections whose runs do not exist yet are skipped.
"""
import glob, itertools, json, math, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
sys.path.insert(0, "scripts")
import pilot_teacher as P
from grnnn.model import forward, make_structure
from grnnn.network import load_network

TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}  # main grid: seed -> tag
N = 2048  # environments used for the references
net = load_network("data/processed"); st = make_structure(net, 2, dtype=torch.float64)
out = {}


def load(tag):
    """Runs of one tag as a dict (empty if the file does not exist)."""
    f = f"results/summaries/pilot_teacher_d23_{tag}.json"
    return json.load(open(f)) if os.path.exists(f) else {}


def final(d, wiring, c, alpha, noise):
    """Final evaluation log F of one run, or None."""
    r = d.get(f"{wiring}|c{c}|a{alpha}|noise{noise}")
    return None if r is None else r["final"]


def hedge(lam, t2):
    """Bet-hedging gain for mismatch variances lam (array) and tolerance t2: (gain, number of directions above t2)."""
    lam = lam[lam > t2]
    return float((lam / (2 * t2) - 0.5 - 0.5 * np.log(lam / t2)).sum()), int(len(lam))


def reference(seed, c, alpha, t2=1.5, group=5):
    """References from the teacher alone, as in pilot_theory.py, for a given group size.

    Returns {"shrink": {...}, "pool": {...}}: log F of the teacher fed the single-signal or the pooled estimate of the
    true signals, and the bet-hedging gain predicted from the covariance of its mismatch (N environments).
    """
    P.GROUP = group
    teacher = P.make_teacher(st, seed, 0.5)
    env = P.Environments(st.n_signals, c, alpha, seed, "cpu", torch.float64)
    s, sensed = env.draw(N)
    a = 1 / (1 + env.sigma ** 2)
    pool = torch.zeros_like(s)
    for g in range(int(env.group.max()) + 1):
        i = torch.nonzero(env.group == g)[:, 0]
        prior = c * torch.ones(len(i), len(i), dtype=torch.float64) + (1 - c) * torch.eye(len(i), dtype=torch.float64)
        pool[:, i] = sensed[:, i] @ torch.linalg.solve(prior + torch.diag(env.sigma[i] ** 2), prior)
    res = {}
    with torch.no_grad():
        th = forward(teacher, st, s)
        for name, est in (("shrink", sensed * a), ("pool", pool)):
            D = forward(teacher, st, est) - th  # mismatch (N, G)
            lam = np.linalg.svd(((D - D.mean(0)) / math.sqrt(N)).numpy(), compute_uv=False) ** 2
            gain, n_dir = hedge(lam, t2)
            res[name] = {"logF": float(-(D ** 2).sum(1).mean() / (2 * t2)), "gain": gain, "n_dir": n_dir}
    P.GROUP = 5
    return res


f2 = lambda x: "     -" if x is None else f"{x:+7.2f}"
ms = lambda v: f"{np.mean(v):+6.2f} ± {np.std(v, ddof=1):4.2f}" if len(v) > 1 else (f"{v[0]:+6.2f}" if len(v) else "-")

# ---- draws: 64 noise draws per training step where the gain fell short of the prediction
rows = []
for label, tag64, tag16, c, alpha, t2 in (("alpha 2, tau^2 1.5", "s64a2", "c", 0.0, 2.0, 1.5), ("alpha 1, tau^2 0.5", "s64t05", "t100_0.5", 0.0, 1.0, 0.5),
                                          ("alpha 1, tau^2 1.5, c 0.7 (earlier check)", "s64", "c", 0.7, 1.0, 1.5)):
    d64, d16 = load(tag64), load(tag16)
    r64, r16, f0 = d64.get(f"sparse|c{c}|a{alpha}|noise1"), d16.get(f"sparse|c{c}|a{alpha}|noise1"), final(d16, "sparse", c, alpha, 0)
    if not r64 or not r16 or f0 is None: continue
    pred = reference(100, c, alpha, t2)["shrink"]["gain"]
    rows.append({"setting": label, "predicted": pred, "gain16": r16["final"] - f0, "gain64": r64["final"] - f0,
                 "gain16_2048": r16["final_2048"] - f0, "gain64_2048": r64["final_2048"] - f0})
if rows:
    print("64 noise draws per training step (seed 100, sparse). Gain = log F with evolvable noise - noise-free; evaluation with 256 draws (2,048 in brackets)")
    for r in rows: print(f"  {r['setting']:42s}: predicted {r['predicted']:6.2f} | 16 draws {r['gain16']:6.2f} ({r['gain16_2048']:6.2f}) | 64 draws {r['gain64']:6.2f} ({r['gain64_2048']:6.2f})")
    out["draws"] = rows

# ---- groups: group size 2, 5, 10 at c = 0.7, alpha = 1
rows = []
for seed in TAGS:
    for group in (2, 5, 10):
        d = load(TAGS[seed]) if group == 5 else load(f"grp{group}_{seed}")
        sp, de = final(d, "sparse", 0.7, 1.0, 0), final(d, "dense", 0.7, 1.0, 0)
        if sp is None or de is None: continue
        ref = reference(seed, 0.7, 1.0, group=group)
        sp1, de1 = final(d, "sparse", 0.7, 1.0, 1), final(d, "dense", 0.7, 1.0, 1)
        rows.append({"seed": seed, "group": group, "sparse": sp, "dense": de, "shrink": ref["shrink"]["logF"], "pool": ref["pool"]["logF"],
                     "gain_sparse": None if sp1 is None else sp1 - sp, "gain_dense": None if de1 is None else de1 - de,
                     "pred_sparse": ref["shrink"]["gain"], "pred_dense": ref["pool"]["gain"]})
if any(r["group"] != 5 for r in rows):
    print("\nGroup size (c = 0.7, alpha = 1). D2: log F of noise-free students and references; D3: gain from evolvable noise, simulated (predicted)")
    print(f"  {'seed':>4} {'group':>5} | {'sparse':>7} {'single':>7} | {'dense':>7} {'pooled':>7} | dense-sparse: sim, references | gain sparse | gain dense")
    for r in rows:
        if r["seed"] not in {x["seed"] for x in rows if x["group"] != 5}: continue
        g = lambda k, p: "       -       " if r[k] is None else f"{r[k]:6.2f} ({r[p]:5.2f})"
        print(f"  {r['seed']:4} {r['group']:5} | {r['sparse']:7.2f} {r['shrink']:7.2f} | {r['dense']:7.2f} {r['pool']:7.2f} | {r['dense']-r['sparse']:+6.2f}, {r['pool']-r['shrink']:+6.2f} | {g('gain_sparse','pred_sparse')} | {g('gain_dense','pred_dense')}")
    for group in (2, 5, 10):
        v = [r for r in rows if r["group"] == group and r["seed"] in {x["seed"] for x in rows if x["group"] != 5}]
        if v: print(f"  mean ± sd over {len(v)} seeds, group {group:2}: dense - sparse {ms([r['dense']-r['sparse'] for r in v])} | pooled - single reference {ms([r['pool']-r['shrink'] for r in v])}"
                    f" | dense student - pooled reference {ms([r['dense']-r['pool'] for r in v])} | sparse student - single reference {ms([r['sparse']-r['shrink'] for r in v])}")
    out["groups"] = rows

# ---- long: 12,000 steps against 4,000 (seeds 100, 200)
rows = []
for seed in (100, 200):
    dl, ds = load(f"L{seed}"), load(TAGS[seed])
    for c in (0.0, 0.7):
        for alpha in (0.0, 1.0):
            row = {"seed": seed, "c": c, "alpha": alpha}
            for w in ("sparse", "dense"):
                for n in (0, 1):
                    row[f"{w}{n}_4k"], row[f"{w}{n}_12k"] = final(ds, w, c, alpha, n), final(dl, w, c, alpha, n)
            if row["sparse0_12k"] is not None: rows.append(row)
if rows:
    print("\nTraining length: 4,000 -> 12,000 steps. log F of noise-free students; gap = dense - sparse; gain = with evolvable noise - noise-free")
    for r in rows:
        gap = lambda k: None if r[f"dense0_{k}"] is None else r[f"dense0_{k}"] - r[f"sparse0_{k}"]
        gain = lambda w, k: None if r[f"{w}1_{k}"] is None or r[f"{w}0_{k}"] is None else r[f"{w}1_{k}"] - r[f"{w}0_{k}"]
        r["gap_4k"], r["gap_12k"] = gap("4k"), gap("12k")
        for w in ("sparse", "dense"): r[f"gain_{w}_4k"], r[f"gain_{w}_12k"] = gain(w, "4k"), gain(w, "12k")
        print(f"  seed {r['seed']} c {r['c']} alpha {r['alpha']}: sparse {f2(r['sparse0_4k'])} -> {f2(r['sparse0_12k'])} | dense {f2(r['dense0_4k'])} -> {f2(r['dense0_12k'])} | gap {f2(r['gap_4k'])} -> {f2(r['gap_12k'])}"
              f" | gain sparse {f2(r['gain_sparse_4k'])} -> {f2(r['gain_sparse_12k'])} | gain dense {f2(r['gain_dense_4k'])} -> {f2(r['gain_dense_12k'])}")
    out["long"] = rows

# ---- d3c: gain from evolvable noise against the correlation, alpha = 1
rows = []
for c in (0.0, 0.35, 0.7, 0.9):
    for seed in TAGS:
        d = load(TAGS[seed])
        v = {(w, n): final(d, w, c, 1.0, n) for w in ("sparse", "dense") for n in (0, 1)}
        if any(x is None for x in v.values()): continue
        ref = reference(seed, c, 1.0)
        rows.append({"c": c, "seed": seed, "gain_sparse": v["sparse", 1] - v["sparse", 0], "gain_dense": v["dense", 1] - v["dense", 0],
                     "pred_sparse": ref["shrink"]["gain"], "pred_dense": ref["pool"]["gain"],
                     "gap_free": v["dense", 0] - v["sparse", 0], "gap_noisy": v["dense", 1] - v["sparse", 1]})
if any(r["c"] in (0.35, 0.9) for r in rows):
    print("\nD3 against the correlation c (alpha = 1; mean ± sd over seeds). Gain = with evolvable noise - noise-free, same seed")
    print(f"  {'c':>4} {'n':>2} | gain sparse: simulated, predicted | gain dense: simulated, predicted | sparse gain - dense gain: simulated, predicted | dense - sparse: noise-free, with noise")
    for c in (0.0, 0.35, 0.7, 0.9):
        v = [r for r in rows if r["c"] == c]
        if not v: continue
        k = lambda name: [r[name] for r in v]
        diff, pdiff = [r["gain_sparse"] - r["gain_dense"] for r in v], [r["pred_sparse"] - r["pred_dense"] for r in v]
        print(f"  {c:4} {len(v):2} | {ms(k('gain_sparse'))}, {np.mean(k('pred_sparse')):6.2f} | {ms(k('gain_dense'))}, {np.mean(k('pred_dense')):6.2f} | {ms(diff)} [{' '.join(f'{x:+.1f}' for x in diff)}], {np.mean(pdiff):+6.2f} | {ms(k('gap_free'))}, {ms(k('gap_noisy'))}")
    sim = np.array([[r["gain_sparse"], r["gain_dense"]] for r in rows]); pred = np.array([[r["pred_sparse"], r["pred_dense"]] for r in rows])
    print(f"  all {sim.size} runs: correlation of simulated with predicted gain {np.corrcoef(sim.ravel(), pred.ravel())[0, 1]:.2f}, root-mean-square difference {np.sqrt(((sim - pred) ** 2).mean()):.2f};"
          f" of (sparse gain - dense gain), {len(rows)} pairs: correlation {np.corrcoef(sim[:, 0] - sim[:, 1], pred[:, 0] - pred[:, 1])[0, 1]:.2f}")
    out["d3c"] = rows

# ---- mutation: D1, SSWM mutation size
D1 = "runs/pilot_teacher/d1/pilot_teacher_d1_"


def parts(k):
    """Run key -> (method, start, mutation size; None for gradient descent)."""
    p = k.split("|"); sm = [float(x[2:]) for x in p if x.startswith("sm")]
    return p[0], p[2], (sm[0] if sm else 0.05) if p[0] == "sswm" else None


out["mutation"] = []
# (teacher seed, K, files of the main D1 runs, files of the mutation-size arm)
for seed, K, main, arm in ((100, 24, "x_*", "ms*"), (100, 96, "x_*", "ms*"), (200, 24, "y_*", "yms*"), (300, 24, "z_*", "zms*")):
    runs = {}
    for f in sorted(glob.glob(D1 + main + ".json") + glob.glob(D1 + arm + ".json")):
        if not f.endswith(".teacher.json"): runs |= json.load(open(f))
    runs = {k: v for k, v in runs.items() if f"|K{K}|" in k}
    if not any("|sm" in k for k in runs): continue
    W = {k: np.array(v["W"]) for k, v in runs.items()}; H = {k: np.array(v["held_out"]) for k, v in runs.items()}
    tau_g = next(iter(runs.values()))["tau"] / math.sqrt(500)
    gd = [k for k in runs if k.startswith("gd")]
    print(f"\nD1: SSWM mutation size, teacher seed {seed}, K = {K} (runs stopped at training log F -0.3). Mean weight correlation between final networks")
    print("  (number of pairs); output difference on 256 new signals in tau_g, pairs from the same start. 'reached' = runs that reached -0.3.")
    print(f"  {'size':>8} {'runs':>4} {'reached':>7} {'steps':>8} {'held':>7} {'sum|W|':>7} | SSWM same start | SSWM different starts | SSWM vs GD, same start | SSWM vs GD, different starts | output difference: SSWM pairs, SSWM vs GD")
    pair = lambda sel: [(float(np.corrcoef(W[a], W[b])[0, 1]), float(np.sqrt(((H[a] - H[b]) ** 2).mean()) / tau_g)) for a, b in sel]
    m = lambda v, j=0: float(np.mean([x[j] for x in v])) if v else float("nan")
    for sm in sorted({parts(k)[2] for k in runs if k.startswith("sswm")}, reverse=True):
        ks = [k for k in runs if parts(k)[0] == "sswm" and parts(k)[2] == sm]
        same = pair([(a, b) for a, b in itertools.combinations(ks, 2) if parts(a)[1] == parts(b)[1]])
        diff = pair([(a, b) for a, b in itertools.combinations(ks, 2) if parts(a)[1] != parts(b)[1]])
        btw = pair([(a, b) for a in ks for b in gd if parts(a)[1] == parts(b)[1]])
        btw_d = pair([(a, b) for a in ks for b in gd if parts(a)[1] != parts(b)[1]])
        row = {"seed": seed, "K": K, "sigma_m": sm, "n": len(ks), "reached": int(sum(runs[k]["train"] > -0.31 for k in ks)),
               "steps": float(np.mean([runs[k]["curve"][-1][0] for k in ks])), "held": float(np.mean([runs[k]["held"] for k in ks])),
               "sumW": float(np.mean([np.abs(W[k]).sum() for k in ks])), "same": [x[0] for x in same], "diff": [x[0] for x in diff],
               "between": [x[0] for x in btw], "between_diff": [x[0] for x in btw_d], "out_same": m(same, 1), "out_between": m(btw, 1)}
        out["mutation"].append(row)
        print(f"  {sm:8} {row['n']:4} {row['reached']:7} {row['steps']:8.0f} {row['held']:7.2f} {row['sumW']:7.0f} | {m(same):.2f} ({len(same)}) | {m(diff):.2f} ({len(diff)}) | {m(btw):.2f} ({len(btw)}) | {m(btw_d):.2f} ({len(btw_d)}) | {row['out_same']:.2f}, {row['out_between']:.2f}")
    gsame = pair([(a, b) for a, b in itertools.combinations(gd, 2) if parts(a)[1] == parts(b)[1]])
    gdiff = pair([(a, b) for a, b in itertools.combinations(gd, 2) if parts(a)[1] != parts(b)[1]])
    print(f"  gradient descent: same start {m(gsame):.2f} ({len(gsame)}), different starts {m(gdiff):.2f} ({len(gdiff)}); output difference {m(gsame, 1):.2f}, {m(gdiff, 1):.2f}; sum|W| {np.mean([np.abs(W[k]).sum() for k in gd]):.0f}")
    out["mutation"].append({"seed": seed, "K": K, "gd_same": [x[0] for x in gsame], "gd_diff": [x[0] for x in gdiff], "gd_sumW": float(np.mean([np.abs(W[k]).sum() for k in gd]))})

json.dump(out, open("results/summaries/pilot_teacher_followup.json", "w"))
