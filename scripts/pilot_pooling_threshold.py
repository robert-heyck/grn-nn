"""Does the pooling ablation depend on the response threshold? (teacher design; see docs/PILOT_LOG.md, 2026-12-01)

The classes of the new connections of the dense wiring (own / pooling / other; pilot_teacher.connection_classes) rest
on which signals a node "responds" to in the teacher: a change of more than RESP per unit of the signal. The results
use RESP = 0.05. Here the ablation of pilot_pooling_edges.py is repeated for RESP = 0.01 to 0.2 on the dense students
without evolvable noise at alpha = 1 (tags c2..g2, seeds 100 to 500; c = 0 and 0.7): final log F on 256 evaluation
environments of the intact student, with its pooling connections set to zero, and with as many randomly chosen
"other" connections set to zero (control). No retraining.
Reads the saved networks in runs/pilot_teacher/<tag>2/ (not committed). Prints one line per (c, RESP), the mean over
seeds, and writes results/summaries/pilot_teacher_pooling_threshold.json: {"c|resp": [per seed: number of pooling
connections, number of own connections, log F intact, log F without pooling, log F without the control, control size]}.
Note: on a CPU the evaluation environments differ from those of the GPU runs, so the intact log F differs by up to 2
from the reported one; the costs (differences on the same environments) are what is compared.
Run from the repository root.
"""
import json, math, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore"); sys.path.insert(0, "scripts")
import pilot_teacher as P
from grnnn.fitness import log_fitness
from grnnn.model import forward, make_structure
from grnnn.network import load_network
dev = "cuda" if torch.cuda.is_available() else "cpu"; print(dev)
net = load_network("data/processed")
st_t, st_d = make_structure(net, 2, device=dev), make_structure(net, 3, device=dev)
d = st_t.n_signals
TAGS = {100: "c", 200: "d", 300: "e", 400: "f", 500: "g"}
res = {}
for seed, tag in TAGS.items():
    teacher = P.make_teacher(st_t, seed, 0.5)
    for c in (0.0, 0.7):
        f = f"runs/pilot_teacher/{tag}2/dense_c{c}_a1.0_noise0.pt"
        if not os.path.exists(f): print("missing", f); continue
        env = P.Environments(d, c, 1.0, seed, dev, torch.float32)
        ev = P.Environments(env.d, env.c, 0.0, 0, **env.kw); ev.group, ev.r, ev.sigma = env.group, env.r, env.sigma
        ev.gen = torch.Generator(device=dev).manual_seed(999)
        s, sensed = ev.draw(256)
        p = {k: v.to(dev) for k, v in torch.load(f, weights_only=True).items()}
        with torch.no_grad():
            theta = forward(teacher, st_t, s)
            full = float(log_fitness(forward(p, st_d, sensed), theta, math.sqrt(1.5)).mean())
        g = torch.Generator().manual_seed(seed)
        for resp in (0.01, 0.02, 0.05, 0.1, 0.2):
            cl = P.connection_classes(teacher, st_t, st_d, env.group, resp)
            m = cl["pooling"]; n = int(m.sum())
            oth = torch.nonzero(cl["other"].flatten())[:, 0]
            pick = oth[torch.randperm(len(oth), generator=g)[:n].to(oth.device)]
            ctrl = torch.zeros(m.numel(), dtype=torch.bool, device=m.device); ctrl[pick] = True; ctrl = ctrl.view_as(m)
            out = []
            for mask in (m, ctrl):
                q = dict(p); q["W"] = p["W"] * ~mask
                with torch.no_grad():
                    out.append(float(log_fitness(forward(q, st_d, sensed), theta, math.sqrt(1.5)).mean()))
            res.setdefault((c, resp), []).append((n, int(cl["own"].sum()), full, out[0], out[1], min(n, len(oth))))
json.dump({f"{c}|{resp}": v for (c, resp), v in res.items()}, open("results/summaries/pilot_teacher_pooling_threshold.json", "w"))
for (c, resp), v in sorted(res.items()):
    v = np.array(v); print(f"c {c} resp {resp:5}: pooling n {v[:,0].mean():9.0f} own n {v[:,1].mean():9.0f} full {v[:,2].mean():7.2f} no_pool {v[:,3].mean():7.2f} (cost {np.mean(v[:,2]-v[:,3]):5.2f}) random other {v[:,4].mean():7.2f} (cost {np.mean(v[:,2]-v[:,4]):5.2f}) seeds {len(v)}")
