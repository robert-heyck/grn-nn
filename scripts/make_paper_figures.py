"""Figures of the written report, one file per deliverable, each with all its panels (a to e).

The panels are those of the presentation figures (make_pres_figures.py draws them; this script only arranges the two
slides of a deliverable into one figure, upper row (a, b) and lower row (c, d, e)). Everything is drawn from the
committed summaries in results/summaries/, so no training run and no raw run output is needed.
Writes, into paper/figures/:
  fig1_d1.png   D1, gradient descent and SSWM both on 16 of the 96 training environments per step (the version used in
                the report); fig1_d1_all_environments.png is the same figure with both methods on all 96 per step.
  fig2_d2.png   D2: dense against sparse wiring without evolvable noise.
  fig3_d3.png   D3: the same with evolvable noise.
fig0_network.png (one frame of results/viewer/network_signals.mp4, the signal L-arginine set to +1) is not redrawn here.
Usage (from the repository root): python scripts/make_paper_figures.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_pres_figures as M
from make_pres_figures import plt

OUT = "paper/figures/"
WIDTH = 12.0  # inches; a full-width figure of a two-column page is about 7 inches, so text is drawn at 0.58 of its size here


def two_rows(heights, name, top, bottom):
    """One figure of two rows: top(subfigure) draws panels a and b, bottom(subfigure) draws c, d and e.

    Args: heights: (upper, lower) row heights in inches; name: file name in OUT; top, bottom: functions of one
        argument, the subfigure to draw into.
    """
    fig = plt.figure(figsize=(WIDTH, sum(heights)), constrained_layout=True)
    upper, lower = fig.subfigures(2, 1, height_ratios=heights, hspace=0.04)
    top(upper)
    bottom(lower)
    fig.savefig(OUT + name)
    plt.close(fig)
    print("wrote", OUT + name)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    D1 = json.load(open(M.SUM + "pilot_teacher_d1_talk.json"))["versions"]
    for version, name in (("minibatch", "fig1_d1.png"), ("all", "fig1_d1_all_environments.png")):
        two_rows((3.9, 4.4), name, lambda f: M.d1_top(f, D1[version]), lambda f: M.d1_bottom(f, D1[version]))
    T, S = M.trajectories(), json.load(open(M.SUM + "pilot_teacher_shared_start.json"))
    two_rows((3.9, 4.1), "fig2_d2.png", lambda f: M.d2_top(f, T), lambda f: M.d2_bottom(f, S, short=True))
    two_rows((6.0, 4.5), "fig3_d3.png", lambda f: M.d3_top(f, T, M.D3_CONDITIONS), lambda f: M.d3_bottom(f, S, M.gene_panel(), short=True))
