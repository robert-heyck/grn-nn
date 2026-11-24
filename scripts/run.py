"""Run one or more configs. Usage: python scripts/run.py configs/a.yaml [more.yaml ...] --seed 100

Base seeds are multiples of 100. Finished runs are skipped, so a stopped sweep can be restarted.
"""

import argparse
from pathlib import Path

import yaml

from grnnn import runs

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("configs", nargs="+")
    a.add_argument("--seed", type=int, required=True)
    args = a.parse_args()
    if args.seed % 100:
        raise SystemExit("the seed must be a multiple of 100 (random streams use seed + offset)")
    for path in args.configs:
        cfg = runs.check_config(yaml.safe_load(Path(path).read_text()))
        try:
            print(path, "->", runs.run(cfg, args.seed), flush=True)
        except FileExistsError as err:
            print("skipped:", err, flush=True)
