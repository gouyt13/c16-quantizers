"""Figure of C16-2D with its Voronoi cells (written to paper/figures/c16_2d.pdf, or to the file given by --out).

Included at 0.44\\linewidth next to c16_4d.pdf (IEEEtran journal, onecolumn, 11pt: 516 pt), so the
canvas has that width and the fonts are printed at their nominal size. Keep the style in sync with
experiments/numerics/figure_c16_4d.py.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.numerics.planar.exact import cells
from c16.codebooks import c16_2d

ROOT = Path(__file__).resolve().parents[3]

FS = 8                                   # font size (pt) at print size
plt.rcParams.update({
    "font.family": ["Times New Roman", "Nimbus Roman", "serif"],
    "font.size": FS,
    "mathtext.fontset": "cm",               # Times text and Computer Modern math, as in the paper
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})
BLUE, RED, TEAL = "#0F4D92", "#B64342", "#42949E"


def main():
    C = c16_2d()
    width = 0.44 * 516 / 72.27                          # 0.44\linewidth in inches
    fig, ax = plt.subplots(figsize=(width, width + 0.6))
    lim = 2.5
    for P in cells(C):
        Q = np.vstack([P, P[:1]])
        ax.plot(Q[:, 0], Q[:, 1], color="0.5", lw=0.6)
    for a in (0.0, 60.0, 120.0):
        t = np.radians(a)
        ax.plot([-2 * lim * np.cos(t), 2 * lim * np.cos(t)], [-2 * lim * np.sin(t), 2 * lim * np.sin(t)],
                color="0.7", lw=0.6, ls="--", zorder=0)
    groups = [(slice(0, 1), "o", "black", "origin"), (slice(1, 4), "v", BLUE, r"$s_0\mathbf{u}_j$"),
              (slice(4, 7), "^", BLUE, r"$s_1\mathbf{u}_j$"), (slice(7, 10), "s", RED, r"$s_2\mathbf{u}_j$"),
              (slice(10, 16), "D", TEAL, r"$\mathcal{R}_j\mathbf{w},\ \mathcal{R}_j\mathcal{F}\mathbf{w}$")]
    for sl, m, c, lab in groups:
        ax.plot(C[sl, 0], C[sl, 1], m, color=c, ms=5.5, label=lab, ls="none")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), handletextpad=0.2, ncol=2,
              borderaxespad=0, labelspacing=0.3, columnspacing=1.5)
    fig.tight_layout(pad=0.3)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures" / "c16_2d.pdf"))
    out = Path(ap.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
