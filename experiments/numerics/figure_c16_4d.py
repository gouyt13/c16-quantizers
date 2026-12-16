"""Figure of C16-4D projected onto one of its two planes (written to paper/figures/c16_4d.pdf, or to the file given by --out).

Included at 0.44\\linewidth next to c16_2d.pdf (IEEEtran journal, onecolumn, 11pt: 516 pt), so the
canvas has that width and the fonts are printed at their nominal size. Keep the style in sync with
experiments/numerics/planar/figure.py.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from c16.codebooks import c16

ROOT = Path(__file__).resolve().parents[2]

FS = 8                                   # font size (pt) at print size
plt.rcParams.update({
    "font.family": ["Times New Roman", "Nimbus Roman", "serif"],
    "font.size": FS,
    "mathtext.fontset": "cm",               # Times text and Computer Modern math, as in the paper
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})
BLUE, RED = "#0F4D92", "#B64342"


def main():
    C = c16()
    rho = np.linalg.norm(C[1])
    gamma = np.linalg.norm(C[7, :2])
    width = 0.44 * 516 / 72.27                          # 0.44\linewidth in inches
    fig, ax = plt.subplots(figsize=(width, width + 0.6))
    lim = 2.5
    t = np.linspace(0, 2 * np.pi, 400)
    for r, ls in ((rho, "-"), (gamma, "--")):
        ax.plot(r * np.cos(t), r * np.sin(t), color="0.7", lw=0.6, ls=ls, zorder=0)
    for a in (0.0, 60.0, 120.0):
        u = np.radians(a)
        ax.plot([-2 * lim * np.cos(u), 2 * lim * np.cos(u)], [-2 * lim * np.sin(u), 2 * lim * np.sin(u)],
                color="0.7", lw=0.6, ls=":", zorder=0)
    first = C[:, :2]
    axis1 = first[1:4]                       # (a u_j, 0)
    prod = first[7::3]                       # (-gamma u_j, .): projection of three points each
    ax.plot(0, 0, "o", color="black", ms=6, ls="none",
            label="origin and $(0,a\\mathbf{u}_j)$")
    ax.plot(axis1[:, 0], axis1[:, 1], "^", color=BLUE, ms=6, ls="none",
            label="$(a\\mathbf{u}_j,0)$")
    ax.plot(prod[:, 0], prod[:, 1], "s", color=RED, ms=6, ls="none",
            label="$(-\\gamma\\mathbf{u}_j,-\\gamma\\mathbf{u}_k)$, $k=0,1,2$")
    for j, (x, y) in enumerate(axis1):
        ax.annotate(f"$\\mathbf{{u}}_{j}$", (x, y), textcoords="offset points", xytext=(5, 4))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), handletextpad=0.2, ncol=1,
              borderaxespad=0, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures" / "c16_4d.pdf"))
    out = Path(ap.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
