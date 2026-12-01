"""Do the new connections of the dense student pool the signals of a group? (teacher design; see docs/PILOT_LOG.md)

For the dense students trained without evolvable noise at alpha = 1 (tags c2..g2, seeds 100 to 500; c = 0 and 0.7), which
start from the sparse student's start with zero weight on every connection E. coli does not have ("new" connections):

1. Function. The student's response to one unit of sensed signal j is written as a combination of the teacher's responses
   to the signals, with coefficients B[k, j] (as in pilot_mechanism.py). Pooling = non-zero B[k, j] for two different
   signals k, j of the same group; the best pooled estimate (posterior mean) gives the expected values A[k, j].
2. Weights. Every new connection (target node i <- source regulator r) is classified by the teacher's responses:
     "own":     the source responds to a signal the target responds to,
     "pooling": not "own", but the source responds to a signal of the same group as a signal the target responds to,
     "other":   neither (different groups, or one of the two responds to no signal).
   A node "responds" to a signal if one unit of it changes the node's teacher value by more than RESP. For each class:
   number of connections, mean absolute weight, share of the total new weight. For pooling connections also the sign
   test: positively correlated signals should move the target the way its own signal does, so the weight should have the
   sign of drive[i, r] = sum over pairs (k, j) of one group, k != j, of (target response to k) * (source response to j).
3. Ablation. Final log F on the 256 evaluation environments, and the mean pooling coefficient, after setting to zero
   (a) the pooling connections, (b) the same number of "other" connections chosen as the largest in absolute weight,
   (c) all new connections.
Reads the saved networks in runs/pilot_teacher/<tag>/ (not committed). Writes results/summaries/pilot_teacher_pooling_edges.json.
Run from the repository root.
"""
import json, math, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
import pilot_teacher as P
from grnnn.fitness import log_fitness
from grnnn.model import forward, make_structure, regulators_forward
from grnnn.network import load_network

T2, ALPHA, RESP = 1.5, 1.0, 0.05
TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = load_network("data/processed")
st_t, st_d = make_structure(net, 2, device=dev), make_structure(net, 3, device=dev)
R, d = st_t.n_reg, st_t.n_signals
new = (st_d.mask.bool() & ~st_t.mask.bool()).cpu().numpy()  # (N, R) connections the dense wiring adds
out = []


def unit_responses(p, st):
    """Change of every node (regulators, then outputs) per unit of each signal, from the all-zero signal: (d, N)."""
    eye, zero = torch.eye(d, device=dev), torch.zeros(1, d, device=dev)
    with torch.no_grad():
        reg = regulators_forward(p, st, eye) - regulators_forward(p, st, zero)
        return torch.cat([reg, forward(p, st, eye) - forward(p, st, zero)], 1)


for seed, tag in TAGS.items():
    teacher = P.make_teacher(st_t, seed, 0.5)
    Jt = unit_responses(teacher, st_t).cpu().numpy()  # (d, N)
    Jo = Jt[:, R:]                                     # outputs only, for the function measure
    G = Jo @ Jo.T
    for c in (0.0, 0.7):
        f = f"runs/pilot_teacher/{tag}2/dense_c{c}_a{ALPHA}_noise0.pt"
        if not os.path.exists(f):
            continue
        env = P.Environments(d, c, ALPHA, seed, dev, torch.float32)
        ev = P.Environments(env.d, env.c, 0.0, 0, **env.kw); ev.group, ev.r, ev.sigma = env.group, env.r, env.sigma
        ev.gen = torch.Generator(device=dev).manual_seed(999)  # the evaluation set of the training runs
        s, sensed = ev.draw(256)
        grp, sig = env.group.cpu().numpy(), env.sigma.cpu().numpy()
        same = (grp[:, None] == grp[None, :]) & ~np.eye(d, dtype=bool)  # pairs of different signals of one group
        A = np.zeros((d, d))  # pooled estimate with the correlation 0.7 (the classes below are the same for both c)
        for g in range(grp.max() + 1):
            i = np.nonzero(grp == g)[0]
            prior = 0.7 * np.ones((len(i), len(i))) + 0.3 * np.eye(len(i))
            A[np.ix_(i, i)] = np.linalg.solve(prior + np.diag(sig[i] ** 2), prior).T
        # classes of the new connections, from the teacher's responses (the same function the training script uses)
        classes = P.connection_classes(teacher, st_t, st_d, env.group, RESP)
        cls = {name: classes[name].cpu().numpy() for name in ("own", "pooling", "other")}
        row_native = int(classes["native_pooling"].sum())  # E. coli connections of the pooling kind
        drive = Jt.T @ same.astype(float) @ Jt[:, :R]                   # (N, R) expected sign of a pooling weight
        p = {k: v.to(dev) for k, v in torch.load(f, weights_only=True).items()}
        W = (p["W"] * st_d.mask).cpu().numpy()
        with torch.no_grad():
            theta = forward(teacher, st_t, s)

        def measure(q):
            """(log F on the evaluation set, mean pooling coefficient B over pairs of one group, the same over other pairs)."""
            with torch.no_grad():
                logF = float(log_fitness(forward(q, st_d, sensed), theta, math.sqrt(T2)).mean())
            Js = unit_responses(q, st_d).cpu().numpy()[:, R:]
            B = np.linalg.solve(G + 1e-6 * np.trace(G) / d * np.eye(d), Jo @ Js.T)
            return logF, float(B[same].mean()), float(B[~same & ~np.eye(d, dtype=bool)].mean()), float(np.diag(B).mean())

        def without(mask):
            """The student with the connections in mask (N, R) set to zero."""
            q = dict(p); q["W"] = p["W"] * torch.as_tensor(~mask, device=dev)
            return q

        row = {"seed": seed, "c": c, "pooled_expected": float(A[same].mean()), "classes": {}, "native_pooling": row_native}
        total = np.abs(W[new]).sum()
        for name, m in cls.items():
            row["classes"][name] = {"n": int(m.sum()), "mean_abs": float(np.abs(W[m]).mean()), "share": float(np.abs(W[m]).sum() / total)}
        m = cls["pooling"]
        big = m & (np.abs(W) > 0.02)  # connections that moved clearly away from their start at zero
        row["sign_agree"] = float((np.sign(W[big]) == np.sign(drive[big])).mean())
        row["sign_agree_weighted"] = float(np.abs(W[m])[np.sign(W[m]) == np.sign(drive[m])].sum() / np.abs(W[m]).sum())
        row["n_big"] = int(big.sum())
        # control for the ablation: as many "other" connections, the largest in absolute weight
        o = np.where(cls["other"], np.abs(W), -1.0)
        thresh = np.sort(o.ravel())[-int(m.sum())]
        control = cls["other"] & (np.abs(W) >= thresh)
        row["control_abs"] = float(np.abs(W[control]).sum()); row["pooling_abs"] = float(np.abs(W[m]).sum())
        for name, q in (("full", p), ("no_pooling", without(m)), ("no_control", without(control)), ("no_own", without(cls["own"])), ("no_new", without(new))):
            row[name] = measure(q)
        sparse = json.load(open(f"results/summaries/pilot_teacher_d23_{tag}.json")).get(f"sparse|c{c}|a{ALPHA}|noise0")
        row["sparse"] = None if sparse is None else sparse["final"]
        out.append(row)

json.dump(out, open("results/summaries/pilot_teacher_pooling_edges.json", "w"))
m = lambda v: f"{np.mean(v):.3f}"
for c in (0.0, 0.7):
    rows = [r for r in out if r["c"] == c]
    if not rows:
        continue
    print(f"\n=== c = {c}, alpha = {ALPHA}, dense student without evolvable noise, mean over {len(rows)} seeds ===")
    print(f"  new connections: {int(new.sum()):,}. Classes (a node responds to a signal if one unit changes its teacher value by more than {RESP}):")
    for name in ("own", "pooling", "other"):
        k = lambda q: [r["classes"][name][q] for r in rows]
        print(f"    {name:8s}: {np.mean(k('n')):9,.0f} connections ({np.mean(k('n')) / new.sum():5.1%}), mean |weight| {np.mean(k('mean_abs')):.4f}, share of the new weight {np.mean(k('share')):5.1%}")
    print(f"  E. coli connections of the pooling kind (not removed in the ablation): {np.mean([r['native_pooling'] for r in rows]):,.0f} of {int(st_t.mask.sum()):,}")
    print(f"  pooling connections with |weight| > 0.02: {np.mean([r['n_big'] for r in rows]):,.0f}; sign as expected for pooling: {m([r['sign_agree'] for r in rows])} of them"
          f" (weighted by |weight| over all pooling connections: {m([r['sign_agree_weighted'] for r in rows])}; 0.5 = chance)")
    print(f"  summed |weight| removed: pooling {np.mean([r['pooling_abs'] for r in rows]):.0f}, control {np.mean([r['control_abs'] for r in rows]):.0f}")
    print(f"  {'network':46s} {'log F':>8} {'pooling coefficient':>20} {'other groups':>13} {'own signal':>11}")
    for name, label in (("full", "dense student"), ("no_pooling", "without its pooling connections"), ("no_control", "without as many other new connections (largest)"),
                        ("no_own", "without its own-signal new connections"), ("no_new", "without all new connections")):
        v = np.array([r[name] for r in rows])
        print(f"  {label:46s} {v[:, 0].mean():8.2f} {v[:, 1].mean():20.4f} {v[:, 2].mean():13.4f} {v[:, 3].mean():11.3f}")
    print(f"  {'sparse student (for comparison)':46s} {np.mean([r['sparse'] for r in rows]):8.2f}       expected pooling coefficient of the best pooled estimate at c = 0.7: {m([r['pooled_expected'] for r in rows])}")
