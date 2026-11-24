"""Write the configs of the quick pilots of D1 and D2 into configs/quick/ (see docs/PILOT_LOG.md)."""
from pathlib import Path

import yaml

OUT = Path("configs/quick")
BASE = {"owner": "Robert", "delta_over_tau": 2, "env_seed": 0, "c": 0.7}


def write(name, **kw):
    """Save one config."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.yaml").write_text(yaml.safe_dump(BASE | kw, sort_keys=True))


d1 = dict(deliverable="D1", network="d1", mode=3, gamma=0.5, batch=None, snapshots="fine", stop_rule=False)
for K in (24, 48, 96):
    write(f"d1_sswm_K{K}", **d1, method="sswm", K=K, max_steps=100000)
    write(f"d1_gd_K{K}", **d1, method="sgd", K=K, lr=0.25, max_steps=10000, init_perturb=0.01)
for gamma in (0.5, 1.0):
    for mode, lr, steps, Ks in ((1, 0.01, 3000, (2, 4, 8)), (3, 0.001, 6000, (128, 256, 384))):
        for K in Ks:
            write(f"d2_m{mode}_K{K}_g{gamma}", deliverable="D2", network="full", mode=mode, method="adam", lr=lr, K=K, gamma=gamma, max_steps=steps,
                  stop_rule=False, target=-0.5, snapshots="minimal")
print(sorted(p.name for p in OUT.glob("*.yaml")))
