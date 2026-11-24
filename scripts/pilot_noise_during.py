"""Pilot 14: does noise help during training? (see docs/PILOT_LOG.md). Run from the repo root.

Trains without noise and, at several steps, computes the gain of a little noise in each node
(fitness.noise_gains; positive = helps). Saves after each setting.
"""
import sys
import time

sys.path.insert(0, "scripts")
import pilots as P
from grnnn import fitness, train_gd

AT = {0, 1, 3, 10, 30, 100, 300, 1000, 1999}
out = []
t0 = time.time()
for label, mode, K, dt, g, lr in (("below capacity", 2, 4, 2, 0.5, 0.01), ("near capacity", 2, 8, 2, 0.5, 0.01),
                                  ("above capacity", 2, 16, 2, 0.5, 0.01), ("below capacity", 3, 16, 2, 0.5, 1e-3),
                                  ("mode 1", 1, 4, 2, 0.5, 0.01)):
    st, p, s, th, tau, info = P.setup("full", mode, K, dt=dt, gamma=g)
    rows = []

    def cb(step, v, q):
        if step in AT:
            gn = fitness.noise_gains({k: t.detach() for k, t in q.items()}, st, s, th, tau)
            tr, ac, o = gn["transcription"], gn["activity"][st.senses], gn["output"]
            rows.append({"step": step, "logF": v, "max_transcription": float(tr.max()), "n_transcription": int((tr > 1e-3).sum()),
                         "max_activity": float(ac.max()), "n_activity": int((ac > 1e-3).sum()),
                         "max_output": float(o.max()), "n_output": int((o > 1e-3).sum())})

    train_gd.train(p, st, s, th, tau, lr, mode, 0, max_steps=2000, stop_rule=False, optimizer="adam", callback=cb)
    out.append({"label": label, "mode": mode, "K": K, "delta_over_tau": dt, "gamma": g, "rows": rows})
    P.save("14", out)
    print(f"\n{label}: mode {mode} K={K} ({time.time() - t0:.0f} s so far)", flush=True)
    for r in rows:
        print("  ", {k: (round(x, 5) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
