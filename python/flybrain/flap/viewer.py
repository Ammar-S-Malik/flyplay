"""Video of a life: the game on the left, both eyes' columns on the right (dorsal up, front at the inner edges).

By default the scripted expert flies; other players import `record` and pass their own flap decisions.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/viewer.py --out results/flap/expert.mp4 --seconds 20
"""

from __future__ import annotations

import argparse
import os
import sys

import imageio_ffmpeg
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
from game import TRAINING, Game, expert  # noqa: E402
from view import FlapEyes  # noqa: E402
from art import Art  # noqa: E402

SCALE = 2  # game pixels to video pixels
EYE = 180  # px, each eye panel's size
SKY_RGB, PILLAR_RGB, GROUND_RGB, FLY_RGB = (223, 232, 240), (51, 51, 51), (154, 154, 138), (204, 51, 51)


_ART = {}


def game_frame(g: Game, i: int = 0) -> np.ndarray:
    """The styled scene (art.py); plain_frame is the flat original."""
    key = id(g.r)
    if key not in _ART:
        _ART[key] = Art(g.r, SCALE)
    return _ART[key].frame(g, i)


def plain_frame(g: Game, i: int = 0) -> np.ndarray:
    r = g.r
    h, w = int(r.ground) + 40, int(r.width)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = SKY_RGB
    img[int(r.ground):] = GROUND_RGB
    for f, c in zip(g.fronts()[i].cpu().numpy(), g.centres[i].cpu().numpy()):
        x0, x1 = int(max(f, 0)), int(min(f + r.pipe_w, w))
        if x1 > x0:
            img[: int(c - r.gap / 2), x0:x1] = PILLAR_RGB
            img[int(c + r.gap / 2): int(r.ground), x0:x1] = PILLAR_RGB
    yy, xx = np.mgrid[0:h, 0:w]
    img[(xx - r.fly_x) ** 2 + (yy - float(g.y[i])) ** 2 <= r.radius ** 2] = FLY_RGB
    return img.repeat(SCALE, 0).repeat(SCALE, 1)


def eye_panel(eyes: FlapEyes, lum: np.ndarray, right: bool) -> np.ndarray:
    m = eyes.col_right if right else ~eyes.col_right
    h = eyes.col_h[m] if right else -eyes.col_h[m]
    px = ((h + 1) / 2 * (EYE - 9) + 4).astype(int)
    py = ((1 - (eyes.col_v[m] + 1) / 2) * (EYE - 9) + 4).astype(int)
    img = np.full((EYE, EYE, 3), (232, 200, 160), np.uint8)
    val = (lum[m] * 255).astype(np.uint8)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dx * dx + dy * dy <= 10:
                img[py + dy, px + dx] = val[:, None]
    return img


def compose(g: Game, eyes: FlapEyes) -> np.ndarray:
    gf = game_frame(g)
    lum = eyes.luminance(g)[0].mean(-1).cpu().numpy()
    panel = np.full((gf.shape[0], 2 * EYE + 30, 3), 255, np.uint8)
    top = (gf.shape[0] - EYE) // 2
    panel[top:top + EYE, 10:10 + EYE] = eye_panel(eyes, lum, False)
    panel[top:top + EYE, 20 + EYE:20 + 2 * EYE] = eye_panel(eyes, lum, True)
    return np.concatenate([gf, panel], 1)


def record(out: str, g: Game, eyes: FlapEyes, decide, seconds: float, fps: int = 25) -> None:
    """Play game 0 for up to `seconds`, deciding each 40 ms with decide(g) -> flap mask, writing every decision."""
    first = compose(g, eyes)
    hgt, wid = first.shape[:2]
    wr = imageio_ffmpeg.write_frames(out, (wid, hgt), fps=fps, quality=7, macro_block_size=1)
    wr.send(None)
    wr.send(np.ascontiguousarray(first).tobytes())
    while not bool(g.done[0]) and float(g.t[0]) < seconds * 1000:
        g.step(decide(g))
        wr.send(np.ascontiguousarray(compose(g, eyes)).tobytes())
    wr.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/flap/expert.mp4")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=5000)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    eyes = FlapEyes(connectome.load(), "t4t5", device="cpu")
    g = Game(1, TRAINING)
    g.reset([0], [a.seed])
    record(a.out, g, eyes, lambda g: expert(g), a.seconds)
    print(f"wrote {a.out}: {float(g.t[0]) / 1000:.1f} s, {int(g.score[0])} pillars")


if __name__ == "__main__":
    main()
