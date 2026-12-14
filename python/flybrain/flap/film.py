"""Video of a trained readout flying: plays a few layouts at once and keeps the longest life.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/film.py \
      --readout-pt results/flap/train/eye_flywire_s0/readout.pt --out results/flap/eye_flywire_s0.mp4

The game is on the left and both eyes' columns on the right, as in viewer.py; the video runs in real time.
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
from game import TRAINING, Game  # noqa: E402
from train import Features, Learner, Senses  # noqa: E402
from viewer import EYE, eye_panel, game_frame  # noqa: E402


def compose(g: Game, senses: Senses, i: int) -> np.ndarray:
    gf = game_frame(g, i)
    lum = senses.eyes.luminance(g)[i].mean(-1).cpu().numpy()
    panel = np.full((gf.shape[0], 2 * EYE + 30, 3), 255, np.uint8)
    top = (gf.shape[0] - EYE) // 2
    panel[top:top + EYE, 10:10 + EYE] = eye_panel(senses.eyes, lum, False)
    panel[top:top + EYE, 20 + EYE:20 + 2 * EYE] = eye_panel(senses.eyes, lum, True)
    return np.ascontiguousarray(np.concatenate([gf, panel], 1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readout-pt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="100000,100001,100002,100003", help="layouts to fly at once")
    p.add_argument("--seconds", type=float, default=125.0, help="the game caps a life at 120 s")
    p.add_argument("--gpu-share", type=float, default=0.15)
    a = p.parse_args()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    ck = torch.load(a.readout_pt, weights_only=False)
    t = argparse.Namespace(**ck["args"])
    seeds = [int(s) for s in a.seeds.split(",")]
    n = len(seeds)

    senses = Senses(t, n, dev)
    feats = Features({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ck["features"].items()},
                     t.pcs, t.history, dev)
    learner = Learner(feats.dim, t, dev, W=ck["W"])
    learner.mx = learner.mx2 = None
    g = Game(n, TRAINING, device=dev)
    g.reset(range(n), seeds)
    senses.eyes.reset()
    senses.warm(g, t.warm)

    stem = os.path.splitext(a.out)[0]
    paths = [f"{stem}_{s}.mp4" for s in seeds]
    first = compose(g, senses, 0)
    hgt, wid = first.shape[:2]
    writers = []
    for i, path in enumerate(paths):
        wr = imageio_ffmpeg.write_frames(path, (wid, hgt), fps=25, quality=7, macro_block_size=1)
        wr.send(None)
        wr.send(compose(g, senses, i).tobytes())
        writers.append(wr)
    open_ = [True] * n

    k = feats.state["k"]
    zprev = torch.zeros(n, k, device=dev)
    z = feats.z(senses.raw(g))
    act = learner.act(feats.x(z, zprev, g.since_flap), 0.0, None)
    steps = 0
    while any(open_) and steps * 40 < a.seconds * 1000:
        g.flap(act.bool() & ~g.done)
        senses.window(g)
        steps += 1
        for i in range(n):
            if open_[i]:
                writers[i].send(compose(g, senses, i).tobytes())
                if bool(g.done[i]):
                    writers[i].close()
                    open_[i] = False
                    print(f"layout {seeds[i]}: {int(g.score[i])} pillars in {steps * 0.04:.1f} s", flush=True)
        zprev = z
        z = feats.z(senses.raw(g))
        act = learner.act(feats.x(z, zprev, g.since_flap), 0.0, None)
        if steps % 250 == 0:
            print(f"{steps * 0.04:.0f} s played, scores {g.score.tolist()}", flush=True)
    for i in range(n):
        if open_[i]:
            writers[i].close()
            print(f"layout {seeds[i]}: {int(g.score[i])} pillars, still flying at {steps * 0.04:.1f} s", flush=True)

    best = int(torch.argmax(g.score.float()))
    os.replace(paths[best], a.out)
    for i, path in enumerate(paths):
        if i != best and os.path.exists(path):
            os.remove(path)
    print(f"kept layout {seeds[best]} ({int(g.score[best])} pillars) as {a.out}", flush=True)


if __name__ == "__main__":
    main()
