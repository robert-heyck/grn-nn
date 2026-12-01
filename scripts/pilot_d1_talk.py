"""D1 summary for the presentation figure (teacher design, 96 training environments; see docs/PILOT_LOG.md).

The figure exists in several versions that differ in how many environments each method uses per step:
  "mixed":     gradient descent on a random 16 of the 96 per step, SSWM on all 96 (runs stopped at training log F -0.3).
  "all":       both on all 96 per step (stopped at -0.3).
  "minibatch": both on a random 16 per step, stopped at training log F -3.3, the level that every SSWM run on 16
               environments reaches at mutation size 0.05 (they do not reach -0.3).
  "minibatch_small": both on a random 16 per step, SSWM with mutation size 0.0125 at the end of its 800,000 steps
               (training log F -0.78 to -0.92), gradient descent stopped at -0.85. Fitness only approximately equal.
Reads the raw D1 runs in runs/pilot_teacher/d1/ (not committed) and writes results/summaries/pilot_teacher_d1_talk.json:
{"versions": {name: version}}, a version being
  "curves":   one long run per method (same teacher, same start): lists of [step, training log F on the 96 environments,
              log F on 256 new environments].
  "pairs":    for every pair of final networks of the same teacher, grouped by kind of pair:
              [weight correlation, output difference on new signals in tau_g].
  "teacher":  for every final network: [weight correlation with the teacher, output difference from the teacher on new
              signals in tau_g], by method.
  "mutation": teacher seed 100, by SSWM mutation size: weight correlations of two SSWM runs from the same start, of an SSWM
              and a gradient descent run from the same start, and of each SSWM run with the teacher; plus the gradient
              descent references. Only the starts that every mutation size was run from are used ("starts").
  and the texts and levels the figure needs. A version whose runs do not all exist yet is left out.
"Same start" = the two runs begin from the identical initial network. tau_g = tau / sqrt(number of outputs) is the
tolerance per gene. Run from the repository root.
"""
import glob, itertools, json, math
import numpy as np

D1 = "runs/pilot_teacher/d1/pilot_teacher_d1_"
K, N_OUT = 96, 500
CATS = ["GD, same start", "GD, different starts", "between, same start", "between, different starts", "SSWM, same start", "SSWM, different starts"]
ALL_SIZES = ["ms96_*"]  # SSWM on all environments at the other mutation sizes (teacher seed 100)

# Per version: what each method does per step; the files (tags, with wildcards) of the gradient descent and SSWM runs of
# each teacher, as (teacher file, gradient descent files, SSWM files); the same for the mutation-size panel (teacher 100);
# the two long runs (tag, shown up to training log F "traj_level"); "level" = stopping level of the compared networks.
VERSIONS = {
    "mixed": dict(
        gd="16 of 96 environments per step", sswm="all 96 environments per step", level=-0.3, traj_level=-0.105,
        teachers=[("x_gd96", ["x_gd96*"], ["x_sswm96*"]), ("y_gd96", ["y_gd96*"], ["y_sswm96*"]), ("z_gd96", ["z_gd96*"], ["z_sswm96*"])],
        mutation=("x_gd96", ["x_gd96*"], ["x_sswm96*"] + ALL_SIZES), curves=("tr_gd96", "tr_sswm96")),
    "all": dict(
        gd="all 96 environments per step", sswm="all 96 environments per step", level=-0.3, traj_level=-0.105,
        teachers=[("x_gd96", ["bx_gdfull96", "gdall_x_i34"], ["x_sswm96*"]), ("y_gd96", ["gdall_y"], ["y_sswm96*"]), ("z_gd96", ["gdall_z"], ["z_sswm96*"])],
        mutation=("x_gd96", ["bx_gdfull96", "gdall_x_i34"], ["x_sswm96*"] + ALL_SIZES), curves=("tr_gdall96", "tr_sswm96")),
    "minibatch": dict(
        gd="16 of 96 environments per step", sswm="16 of 96 environments per step", level=-3.3, traj_level=-3.3,
        teachers=[("x_gd96", ["lv33_gd96_*"], ["lv33_s16_0.05_*"])],
        mutation=("x_gd96", ["lv33_gd96_*"], ["lv33_s16_*"]), curves=("lv33_gd96_a", "lv33_s16_0.05_a0")),
    "minibatch_small": dict(
        gd="16 of 96 environments per step", sswm="16 of 96 environments per step, mutation size 0.0125", level=-0.85, traj_level=-0.95,
        teachers=[("x_gd96", ["lv085_gd96_*"], ["bx96_s16_0.0125_*"])],
        mutation=None, curves=("tr_gd96", "bx96_s16_0.0125_a")),
}


class Missing(Exception):
    """Raised when the runs of a version do not all exist yet."""


def load(patterns):
    """All runs with K training environments in the files matching the patterns (tags with wildcards): {run key: run}."""
    runs = {}
    for p in patterns:
        files = [f for f in sorted(glob.glob(D1 + p + ".json")) if not f.endswith(".teacher.json")]
        if not files:
            raise Missing(p)
        for f in files:
            for k, v in json.load(open(f)).items():
                if f"|K{K}|" in k or k.endswith(f"|K{K}"):
                    if k in runs:
                        raise ValueError(f"run key {k} appears in two files of {patterns}")
                    runs[k] = v
    return runs


def corr(a, b):
    """Pearson correlation of two weight vectors."""
    return float(np.corrcoef(a, b)[0, 1])


def out_diff(run_a, run_b):
    """Root-mean-square difference of the outputs of two runs on the 256 new signals, in tau_g."""
    d = np.array(run_a["held_out"]) - np.array(run_b["held_out"])
    return float(np.sqrt((d ** 2).mean()) / (run_a["tau"] / math.sqrt(N_OUT)))


def to_teacher(run, T):
    """[weight correlation with the teacher, output difference from the teacher in tau_g] of one run.

    The second follows from the held-out log F = -mean_e sum_g (x - theta)^2 / (2 tau^2): the mean squared difference per
    gene in units of tau_g^2 is -2 log F.
    """
    return [corr(np.array(run["W"]), T), math.sqrt(-2 * run["held"])]


start = lambda k: k.split("|")[2]  # start (initial network) of a run key
size = lambda k: next((float(x[2:]) for x in k.split("|") if x.startswith("sm")), 0.05)  # SSWM mutation size of a run key
mean = lambda v, j=None: float(np.mean([x if j is None else x[j] for x in v])) if len(v) else float("nan")


def build(spec):
    """Summary of one version (see the module docstring)."""
    out = {"gd": spec["gd"], "sswm": spec["sswm"], "level": spec["level"], "traj_level": spec["traj_level"], "curves": {},
           "pairs": {c: [] for c in CATS}, "teacher": {"gd": [], "sswm": []}, "final": {"gd": [], "sswm": []}, "teachers": len(spec["teachers"])}
    for name, tag in zip(("gd", "sswm"), spec["curves"]):
        runs = load([tag])
        out["curves"][name] = runs[min(runs, key=lambda k: (start(k), len(k)))]["curve"]  # the run from start 0 without repeat index
    for teacher, gd_files, sswm_files in spec["teachers"]:
        T = np.array(json.load(open(D1 + teacher + ".teacher.json"))["W"])
        runs = load(gd_files) | load(sswm_files)
        W = {k: np.array(v["W"]) for k, v in runs.items()}
        for a, b in itertools.combinations(sorted(runs), 2):
            ma, mb = a.split("|")[0], b.split("|")[0]
            same = "same start" if start(a) == start(b) else "different starts"
            cat = (("GD, " if ma == "gd" else "SSWM, ") + same) if ma == mb else "between, " + same
            out["pairs"][cat].append([corr(W[a], W[b]), out_diff(runs[a], runs[b])])
        for k, v in runs.items():
            out["teacher"][k.split("|")[0]].append(to_teacher(v, T))
            out["final"][k.split("|")[0]].append(v["train"])  # training log F of the compared network
    out["mutation"] = None
    if spec["mutation"]:
        teacher, gd_files, sswm_files = spec["mutation"]
        T = np.array(json.load(open(D1 + teacher + ".teacher.json"))["W"])
        g, s = load(gd_files), load(sswm_files)
        # SSWM runs that ended at their step cap without reaching the stopping level are left out (and listed)
        short = {k: v["train"] for k, v in s.items() if v["train"] < spec["level"] - 0.1 * abs(spec["level"])}
        s = {k: v for k, v in s.items() if k not in short}
        # only the starts that every mutation size (and gradient descent) was run from: the correlation depends on the start,
        # so a size with extra starts would otherwise show a different mean and a wider spread for that reason alone
        common = set.intersection({start(k) for k in g}, *({start(k) for k in s if size(k) == sm} for sm in {size(k) for k in s}))
        g, s = ({k: v for k, v in d.items() if start(k) in common} for d in (g, s))
        W = {k: np.array(v["W"]) for k, v in (g | s).items()}
        rows = []
        for sm in sorted({size(k) for k in s}):
            ks = [k for k in s if size(k) == sm]
            rows.append({"sigma_m": sm, "runs": len(ks), "steps": float(np.mean([s[k]["curve"][-1][0] for k in ks])),
                         "train": float(np.mean([s[k]["train"] for k in ks])), "sumW": float(np.mean([np.abs(W[k]).sum() for k in ks])),
                         "same": [corr(W[a], W[b]) for a, b in itertools.combinations(ks, 2) if start(a) == start(b)],
                         "between": [corr(W[a], W[b]) for a in ks for b in g if start(a) == start(b)],
                         "teacher": [corr(W[k], T) for k in ks]})
        out["mutation"] = {"starts": sorted(common), "not_reached": short, "rows": rows, "gd_sumW": float(np.mean([np.abs(W[k]).sum() for k in g])),
                           "gd_same": [corr(W[a], W[b]) for a, b in itertools.combinations(g, 2) if start(a) == start(b)],
                           "gd_diff": [corr(W[a], W[b]) for a, b in itertools.combinations(g, 2) if start(a) != start(b)],
                           "gd_teacher": [corr(W[k], T) for k in g]}
    return out


out = {"K": K, "versions": {}}
for name, spec in VERSIONS.items():
    try:
        v = out["versions"][name] = build(spec)
    except (Missing, FileNotFoundError) as e:
        print(f"\nversion '{name}' skipped: runs not there yet ({e})")
        continue
    print(f"\n=== version '{name}': gradient descent on {v['gd']}; SSWM on {v['sswm']}; {v['teachers']} teacher(s) ===")
    for m in ("gd", "sswm"):
        f = v["final"][m]
        print(f"  {m:5s}: {len(f)} final networks, training log F {np.mean(f):.2f} (range {min(f):.2f} to {max(f):.2f})")
    print(f"  {'kind of pair':28s} {'pairs':>5} {'weight correlation':>19} {'output difference (tau_g)':>26}")
    for c in CATS:
        print(f"  {c:28s} {len(v['pairs'][c]):5d} {mean(v['pairs'][c], 0):19.2f} {mean(v['pairs'][c], 1):26.2f}")
    for label, key in (("GD vs teacher", "gd"), ("SSWM vs teacher", "sswm")):
        print(f"  {label:28s} {len(v['teacher'][key]):5d} {mean(v['teacher'][key], 0):19.2f} {mean(v['teacher'][key], 1):26.2f}")
    for m, c in v["curves"].items():
        hit = next((r for r in c if r[1] >= v["traj_level"]), c[-1])
        print(f"  long run {m}: training log F {v['traj_level']} at step {hit[0]} (new environments {hit[2]:.3f}); run ends at step {c[-1][0]}, {c[-1][1]:.3f}")
    if v["mutation"]:
        M = v["mutation"]
        print(f"  Mutation size (teacher 100, starts {M['starts']}): mean weight correlation (number of pairs). Left out, level not reached: {M['not_reached'] or 'none'}")
        print(f"  {'size':>9} {'runs':>4} {'train':>6} {'steps':>8} {'sum|W|':>7} {'SSWM pair':>12} {'SSWM vs GD':>12} {'SSWM vs teacher':>16}")
        for r in M["rows"]:
            print(f"  {r['sigma_m']:9g} {r['runs']:4d} {r['train']:6.2f} {r['steps']:8.0f} {r['sumW']:7.0f} {mean(r['same']):8.2f} ({len(r['same'])}) {mean(r['between']):8.2f} ({len(r['between'])}) {mean(r['teacher']):12.2f}")
        print(f"  gradient descent: same start {mean(M['gd_same']):.2f} ({len(M['gd_same'])}), different starts {mean(M['gd_diff']):.2f} ({len(M['gd_diff'])}), "
              f"vs teacher {mean(M['gd_teacher']):.2f}, sum|W| {M['gd_sumW']:.0f}")
json.dump(out, open("results/summaries/pilot_teacher_d1_talk.json", "w"))
