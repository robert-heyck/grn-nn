"""Summary of the D2/D3 pilot grid (teacher design; see docs/PILOT_LOG.md). Run from the repository root.

Reads results/summaries/pilot_teacher_d23_{c,d,e,f,g}.json (seeds 100 to 500) and the tolerance-arm files, prints
per-condition tables (mean and standard deviation over seeds) and writes pilot_teacher_d23_grid_summary.json.
"""
import json, os, numpy as np, warnings
warnings.filterwarnings("ignore")
from grnnn.network import load_network
from scipy.stats import spearmanr
net = load_network("data/processed"); sens = (net["sensor_sign"][:248] != 0); has = sens.any(1); nodes = net["nodes"]["name"].tolist()
TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}
def load(tag):
    f = f"results/summaries/pilot_teacher_d23_{tag}.json"
    return json.load(open(f)) if os.path.exists(f) else {}
D = {s: load(t) for s, t in TAGS.items()}
ms = lambda v: (f"{np.mean(v):+7.2f} ± {np.std(v, ddof=1):4.2f}" if len(v) > 1 else (f"{v[0]:+7.2f}       " if len(v) else "   -          ")) + f" (n={len(v)})"
def get(s, w, c, a, n, field="final"):
    r = D[s].get(f"{w}|c{c}|a{a}|noise{n}"); return None if r is None else r[field]
print("D2: noise-free students. log F (mean ± sd over seeds); gap = dense - sparse per seed")
out = {"d2": [], "d3": [], "tau": []}
for c in (0.0, 0.35, 0.7, 0.9):
    for a in (0.0, 0.5, 1.0, 2.0):
        sp, de, gap, per = [], [], [], []
        for s in TAGS:
            x, y = get(s, "sparse", c, a, 0), get(s, "dense", c, a, 0)
            if x is not None and y is not None: sp.append(x); de.append(y); gap.append(y - x); per.append(f"{s}:{y-x:+.2f}")
        if gap:
            print(f"  c {c:4} alpha {a:3}: sparse {ms(sp)} dense {ms(de)} gap {ms(gap)}  [{' '.join(per)}]")
            out["d2"].append({"c": c, "alpha": a, "sparse": sp, "dense": de, "gap": gap})
print("\nD3: evolvable noise. gain = noisy - noise-free (same seed); noisy sensors = sensor noise > 0.3 (of 130); rho = Spearman(sensor noise, unpredictable variance)")
for c in (0.0, 0.35, 0.7, 0.9):
    for a in (0.0, 0.5, 1.0, 2.0):
        row = {"c": c, "alpha": a}
        for w in ("sparse", "dense"):
            gain, g2048, cnt, rho, tot, prom, off = [], [], [], [], [], [], []; by = {}
            for s in TAGS:
                r1, f0 = D[s].get(f"{w}|c{c}|a{a}|noise1"), get(s, w, c, a, 0)
                if r1 is None or f0 is None: continue
                z = np.array(r1["sensor_noise"]); p = np.array(r1["promoter_noise"]); v = (sens * np.array(r1["remaining"])[None, :]).sum(1)
                gain.append(r1["final"] - f0); by[s] = r1["final"] - f0; g2048.append(r1["final_2048"] - f0); cnt.append(int((z[has] > 0.3).sum())); tot.append(float((z[has] ** 2).sum()))
                prom.append(int((p[:248] > 0.3).sum())); off.append(r1["noise_off"] - f0)
                if a > 0: rho.append(spearmanr(v[has], z[has]).statistic)
            row[w] = {"by": by, "gain": gain, "gain2048": g2048, "count": cnt, "rho": rho, "sumvar": tot}
            if gain: print(f"  c {c:3} alpha {a:3} {w:6}: gain {ms(gain)} | 2048 draws {np.mean(g2048):+6.2f} | noisy sensors {cnt} | noisy promoters (regulators) {prom} | rho {[round(float(x),2) for x in rho]} | noise switched off, vs noise-free run {np.mean(off):+5.2f}")
        if row.get("sparse", {}).get("gain") and row.get("dense", {}).get("gain"):
            d = [row["sparse"]["by"][k] - row["dense"]["by"][k] for k in row["sparse"]["by"] if k in row["dense"]["by"]]
            print(f"      sparse gain - dense gain: {ms(d)}  [{' '.join(f'{x:+.2f}' for x in d)}]")
        out["d3"].append(row)
print("\nMost often noisy sensors at alpha = 1 (runs with noise > 0.3, of all alpha = 1 noisy runs):")
cnt, n = np.zeros(248), 0
for s in TAGS:
    for k, r in D[s].items():
        if k.endswith("a1.0|noise1"): cnt += np.array(r["sensor_noise"]) > 0.3; n += 1
print("  ", n, "runs:", ", ".join(f"{nodes[i]} {int(cnt[i])}" for i in np.argsort(-cnt)[:14] if cnt[i] > 0))
print("\nD3 tolerance arm: sparse, c 0, alpha 1")
for s in (100, 200):
    for t2 in (0.5, 1.5, 4.5, 15.0):
        d = D[s] if t2 == 1.5 else load(f"t{s}_{t2}")
        r1, r0 = d.get("sparse|c0.0|a1.0|noise1"), d.get("sparse|c0.0|a1.0|noise0")
        if not r1 or not r0: continue
        z = np.array(r1["sensor_noise"]); p = np.array(r1["promoter_noise"])
        print(f"  seed {s} tau^2 {t2:4}: noise-free {r0['final']:7.2f} noisy {r1['final']:7.2f} gain {r1['final']-r0['final']:+6.2f} (in units of 1/tau^2: squared distance removed {2*t2*(r1['final']-r0['final']):6.1f}) | sensors > 0.3: {(z[has]>0.3).sum():2d}, > 1: {(z[has]>1).sum()}, sum var {np.sum(z[has]**2):5.1f} | promoters > 0.3 {(p[:248]>0.3).sum()} | top {', '.join(f'{nodes[i]} {z[i]:.1f}' for i in np.argsort(-z*has)[:4])}")
        out["tau"].append({"seed": s, "tau2": t2, "free": r0["final"], "noisy": r1["final"], "count": int((z[has] > 0.3).sum()), "sumvar": float(np.sum(z[has] ** 2))})
json.dump(out, open("results/summaries/pilot_teacher_d23_grid_summary.json", "w"))
print("\nruns per seed:", {s: len(d) for s, d in D.items()})
