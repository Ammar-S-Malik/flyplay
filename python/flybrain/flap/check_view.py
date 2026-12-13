"""A picture to check the eye view: the game beside what each eye's columns see, for the fly above, level with
and below the next gap. A gap above the fly should brighten the upper part of both eye lattices.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/check_view.py --out results/flap/view.png
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
from game import TRAINING, Game  # noqa: E402
from view import FlapEyes  # noqa: E402


def draw_game(ax, g: Game, i: int) -> None:
    r = g.r
    ax.add_patch(plt.Rectangle((0, 0), r.width, r.ground, color="#dfe8f0"))
    ax.add_patch(plt.Rectangle((0, r.ground), r.width, r.height - r.ground, color="#9a9a8a"))
    fr = g.fronts()[i].numpy()
    for f, c in zip(fr, g.centres[i].numpy()):
        if -r.pipe_w < f < r.width:
            ax.add_patch(plt.Rectangle((f, 0), r.pipe_w, c - r.gap / 2, color="#333"))
            ax.add_patch(plt.Rectangle((f, c + r.gap / 2), r.pipe_w, r.ground - c - r.gap / 2, color="#333"))
    ax.add_patch(plt.Circle((r.fly_x, float(g.y[i])), r.radius, color="#c33"))
    ax.set_xlim(0, r.width)
    ax.set_ylim(r.height, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/flap/view.png")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    conn = connectome.load()
    eyes = FlapEyes(conn, "t4t5", device="cpu")
    g = Game(3, TRAINING)
    g.reset([0, 1, 2], [7, 7, 7])
    g.advance(1600)  # bring the first pillar close
    c = float(g.centres[0, int(g.next_pipe()[0])])
    g.y[:] = torch.tensor([c - 90.0, c, c + 90.0])  # above, level with, below the gap's centre
    lum = eyes.luminance(g).mean(-1).numpy()
    fig, axs = plt.subplots(3, 3, figsize=(11, 10))
    for i, name in enumerate(["fly above the gap", "fly level with the gap", "fly below the gap"]):
        draw_game(axs[i, 0], g, i)
        axs[i, 0].set_title(name)
        for j, (side, m) in enumerate((("left eye", ~eyes.col_right), ("right eye", eyes.col_right))):
            ax = axs[i, j + 1]
            h = eyes.col_h[m] if side == "right eye" else -eyes.col_h[m]
            ax.scatter(h, eyes.col_v[m], c=lum[i, m], cmap="gray", vmin=0, vmax=1, s=18, marker="h")
            ax.set_title(side)
            ax.set_facecolor("#e8c8a0")
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_ylabel("dorsal up")
    fig.suptitle("Eye columns' luminance (dorsal up; front at the inner edge, behind at the outer edge; tan = no column)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=90)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
