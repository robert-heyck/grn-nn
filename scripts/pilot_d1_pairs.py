"""Pairwise comparison of the D1 pilot runs (teacher design; see docs/PILOT_LOG.md). Run from the repository root.

For each teacher (tags x_ = seed 100, y_ = seed 200, z_ = seed 300) and number of environments K: weight correlation and held-out output
difference (in tau_g) for every pair of final networks, grouped by method and by same or different start.
Reads the raw runs in runs/pilot_teacher/d1/ (not committed). Writes results/summaries/pilot_teacher_d1_pairs.json.
"""
import json, glob, itertools, numpy as np
N_OUT = 500
CATS = ["GD, same start", "GD, different starts", "SSWM, same start", "SSWM, different starts", "between, same start", "between, different starts"]
allrows = {}
for pre, seed in (("x", 100), ("y", 200), ("z", 300)):
    if not glob.glob(f"runs/pilot_teacher/d1/pilot_teacher_d1_{pre}_gd*.teacher.json"): continue  # teacher not run
    r = {}
    for f in sorted(glob.glob(f"runs/pilot_teacher/d1/pilot_teacher_d1_{pre}_*.json")):
        if f.endswith(".teacher.json"): continue
        r |= json.load(open(f))
    T = np.array(json.load(open(glob.glob(f"runs/pilot_teacher/d1/pilot_teacher_d1_{pre}_gd*.teacher.json")[0]))["W"])
    for K in (24, 96):
        keys = sorted(k for k in r if f"|K{K}|" in k)
        if not keys: continue
        tau_g = r[keys[0]]["tau"] / np.sqrt(N_OUT)
        print(f"\n=== teacher seed {seed}, K = {K}: {len(keys)} runs ===")
        for m in ("gd", "sswm"):
            ks = [k for k in keys if k.startswith(m)]
            W = np.array([r[k]["W"] for k in ks])
            print(f"  {m:5s} n={len(ks):2d} steps {np.mean([r[k]['curve'][-1][0] for k in ks]):7.0f} train {np.mean([r[k]['train'] for k in ks]):.2f} (worst {min(r[k]['train'] for k in ks):.2f}) held {np.mean([r[k]['held'] for k in ks]):6.2f} ({min(r[k]['held'] for k in ks):.2f} to {max(r[k]['held'] for k in ks):.2f}) | sum|W| {np.abs(W).sum(1).mean():.0f} | corr with teacher {np.mean([np.corrcoef(w, T)[0,1] for w in W]):.2f}")
        W = {k: np.array(r[k]["W"]) for k in keys}; H = {k: np.array(r[k]["held_out"]) for k in keys}
        g = {c: [] for c in CATS}
        for a, b in itertools.combinations(keys, 2):
            ma, mb, ia, ib = a.split("|")[0], b.split("|")[0], a.split("|")[2], b.split("|")[2]
            same = "same start" if ia == ib else ("different starts")
            cat = (("GD, " if ma == "gd" else "SSWM, ") + same) if ma == mb else "between, " + same
            g[cat].append((np.corrcoef(W[a], W[b])[0, 1], np.sqrt(((H[a] - H[b]) ** 2).mean()) / tau_g))
        for c in CATS:
            v = np.array(g[c])
            if len(v): print(f"  {c:26s} pairs {len(v):3d}: weight corr {v[:,0].mean():.2f} ({v[:,0].min():.2f}-{v[:,0].max():.2f}) | held-out output difference {v[:,1].mean():.2f} tau_g ({v[:,1].min():.2f}-{v[:,1].max():.2f})")
        allrows[(seed, K)] = {c: np.array(g[c]).tolist() for c in CATS}
json.dump({f"{s}|{K}": v for (s, K), v in allrows.items()}, open("results/summaries/pilot_teacher_d1_pairs.json", "w"))
