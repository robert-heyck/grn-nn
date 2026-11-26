"""Statistics of the base network's response to one unit of each signal (reference-centered convention).

Run from the repository root. Writes results/figures/unit_response_stats.png.
"""
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from grnnn.network import load_network
from grnnn.model import make_structure, init_params, forward, regulators_forward, BETA
net = load_network("data/processed"); st = make_structure(net, 2, dtype=torch.float64)
d, R, G = st.n_signals, st.n_reg, st.n_out; names = net["signals"]["name"].tolist(); kinds = net["signals"]["kind"].tolist()
p = init_params(st, 1.0)
xref = torch.full((R,), BETA - np.log(2.0), dtype=torch.float64) - np.log(2.0) * st.senses.double()
p["b"] = -(p["W"] * st.mask) @ xref
z = torch.zeros(1, d, dtype=torch.float64); I = torch.eye(d, dtype=torch.float64)
x0 = forward(p, st, z)[0]; assert torch.allclose(x0, torch.full_like(x0, BETA - np.log(2)))
out = {}
for amp in (1.0, -1.0):
    X = (forward(p, st, amp * I) - x0).numpy(); A = np.abs(X); out[amp] = X
    nz = A > 1e-9
    print(f"\n===== s = {amp:+.0f} =====")
    print(f"(signal, gene) pairs: {X.size}; nonzero: {nz.sum()} ({nz.mean():.1%})")
    v = X[nz]; a = np.abs(v)
    print("of nonzero responses: up", f"{(v>0).mean():.2f}", "| |x| quantiles 10/25/50/75/90/99:", np.round(np.quantile(a, [.1,.25,.5,.75,.9,.99]), 3))
    for lo, hi in ((0, .01), (.01, .1), (.1, .3), (.3, .7), (.7, 2), (2, 1e9)):
        print(f"   |x| in [{lo}, {hi}): {((a>=lo)&(a<hi)).mean():.3f}")
    ls = lambda h: np.log(2) - np.log1p(np.exp(-h))
    canon = [ls(w * ls(sb * amp)) for sb in (1, -1) for w in (1, -1)]
    print("   canonical single-route values", np.round(canon, 3), "-> share of nonzero responses within 1e-6 of one:", f"{np.isclose(v[:, None], np.array(canon)[None], atol=1e-6).any(1).mean():.2f}")
    n_any = nz.sum(1); n1 = (A > 0.1).sum(1); mx = A.max(1); rms = np.sqrt((X**2).mean(1)); l2 = np.linalg.norm(X, axis=1)
    q = lambda u: np.round(np.quantile(u, [0, .25, .5, .75, .9, 1]), 2)
    print("per signal (min/25/50/75/90/max): genes reached", q(n_any), "| genes >0.1", q(n1), "| largest |x|", q(mx), "| L2 norm", q(l2))
    print("per signal: sum of x over genes (net up/down) quantiles", q(X.sum(1)))
    o = np.argsort(-l2)[:12]
    for i in o: print(f"   {names[i][:34]:34s} {kinds[i][:5]:5s} reached {n_any[i]:5d}  >0.1 {n1[i]:5d}  up/down(>0.1) {(X[i]>.1).sum():4d}/{(X[i]<-.1).sum():4d}  largest {mx[i]:5.2f}  norm {l2[i]:6.2f}")
    per_gene = nz.sum(0); pg1 = (A > 0.1).sum(0)
    print("per gene: signals reaching it", q(per_gene), "| signals moving it >0.1", q(pg1), "| genes reached by no signal:", (per_gene == 0).sum(), "| genes never moved >0.1:", (pg1 == 0).sum())
    sv = np.linalg.svd(X, compute_uv=False); print("participation ratio", round((sv**2).sum()**2/(sv**4).sum(), 1), "| share of total squared response from top 5 signals:", round(np.sort(l2**2)[-5:].sum()/(l2**2).sum(), 2))
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
fig, ax = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
for r, amp in enumerate((1.0, -1.0)):
    X = out[amp]; A = np.abs(X); v = X[A > 1e-9]
    a0 = ax[r, 0]; bins = np.linspace(-1.5, 1.5, 121)
    a0.hist(np.clip(v, -1.5, 1.5), bins=bins, color=MUTED); a0.set_yscale("log")
    a0.set_xlabel("gene response  x̂  (clipped at ±1.5)"); a0.set_ylabel("(signal, gene) pairs"); a0.set_title(f"s = {amp:+.0f}: all nonzero responses", loc="left", fontsize=10)
    a1 = ax[r, 1]; n1 = (A > 0.1).sum(1); a1.bar(range(d), np.sort(n1)[::-1], color=BLUE, width=1); a1.set_yscale("symlog", linthresh=1)
    a1.set_xlabel("signal rank"); a1.set_ylabel("genes with |x̂| > 0.1"); a1.set_title("genes moved, per signal", loc="left", fontsize=10)
    a2 = ax[r, 2]; mx = A.max(1); a2.bar(range(d), np.sort(mx)[::-1], color=ORANGE, width=1); a2.set_yscale("log")
    a2.axhline(0.36 if amp < 0 else 0.21, color=INK, lw=0.8, ls="--"); a2.set_xlabel("signal rank"); a2.set_ylabel("largest |x̂| of any gene")
    a2.set_title("largest response per signal (dashed: one route)", loc="left", fontsize=10)
for a in ax.flat: a.spines[["top", "right"]].set_visible(False)
fig.savefig("results/figures/unit_response_stats.png", dpi=160)
