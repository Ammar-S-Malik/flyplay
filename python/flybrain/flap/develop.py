"""Step B1, development: one input gain per neuron, set by homeostatic scaling, then frozen.

FlappyFly's idea (baltap/FlappyFly docs/DESIGN.md), reimplemented. The wiring stays exactly as it is; each
neuron's gain multiplies all the synaptic input it receives (lif.Brain.gain). While the fly watches flight
scenes, each gain is pulled towards the firing set point of the neuron's class:

    optic lobe 10 Hz, visual projection and centrifugal 8, central brain 5, descending 6,
    Kenyon cells 1.5, MBONs 8, dopamine neurons (PAM, PPL1) 3

(FlappyFly's values; its eye set point, 12 Hz, is the input rate here, set by --max-rate.) The update,
after each window of about 100 ms, with r the neuron's rate averaged over the batch and an exponential
average over about 1 s:

    log gain += eta * window_s * clip((target - r) / target, -1, 1),   gain kept in [--min-gain, --max-gain]

eta is 0.25 per second for --fast-s seconds, then 0.08 for --slow-s seconds (FlappyFly's schedule: 40 s and
150 s). Neurons left out (gain 1): the input neurons themselves, and sensory neurons that get no input in
this game (olfactory, mechanosensory and so on; they would only climb to the gain limit).

The scenes are the game itself on development layouts (seeds 20000 and up, never used for testing), flown by
the expert with detours, so the fly sees gaps above, below and level, and crashes and restarts. Nothing here
reads the score.

Writes --out/<wiring>_<inputs>.pt (the gains and the settings) and a log of each class's rate.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/develop.py --wiring flywire --out results/flap/develop
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from eyes import INPUT_SETS  # noqa: E402
from game import TRAINING, Detours, Game  # noqa: E402
from view import FlapEyes  # noqa: E402

SET_POINTS = {"optic": 10.0, "visual_projection": 8.0, "visual_centrifugal": 8.0, "central": 5.0,
              "descending": 6.0, "ascending": 5.0, "motor": 5.0, "endocrine": 5.0,
              "KC": 1.5, "MBON": 8.0, "DAN": 3.0}


def classes(conn, inputs: str) -> pd.Series:
    """Each neuron's set-point class, or 'fixed' (gain 1)."""
    c = conn.cells
    t = c["type"].fillna("").astype(str)
    cls = c["super_class"].fillna("central").astype(str).copy()
    cls[t.str.fullmatch(r"KC.*")] = "KC"
    cls[t.str.fullmatch(r"MBON.*")] = "MBON"
    cls[t.str.fullmatch(r"PAM.*|PPL1.*")] = "DAN"
    cls[cls.isin(["sensory", "sensory_ascending"])] = "fixed"
    cls[t.isin(INPUT_SETS[inputs])] = "fixed"
    cls[~cls.isin(list(SET_POINTS) + ["fixed"])] = "central"
    return cls.reset_index(drop=True)


def load_gains(path: str, n: int, device) -> torch.Tensor:
    d = torch.load(path, weights_only=False)
    g = d["gain"].to(device).reshape(n, 1)
    return g


def wiring(real, name: str):
    base, _, gain = name.partition("x")
    conn = real if base == "flywire" else real.shuffled(1000 + int(base.removeprefix("shuffle")))
    return conn, (float(gain) if gain else 1.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wiring", default="flywire")
    p.add_argument("--inputs", default="photoreceptors")
    p.add_argument("--max-rate", type=float, default=60.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--fast-s", type=float, default=40.0)
    p.add_argument("--slow-s", type=float, default=150.0)
    p.add_argument("--window-ms", type=float, default=96.0)
    p.add_argument("--min-gain", type=float, default=0.05)
    p.add_argument("--max-gain", type=float, default=20.0)
    p.add_argument("--gpu-share", type=float, default=0.35)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    torch.manual_seed(11)
    dev = "cuda"
    real = connectome.load()
    conn, wgain = wiring(real, a.wiring)
    prm = lif.Params()
    brain = lif.Brain(conn.matrix(prm.w_syn * wgain, dev), a.batch, prm)
    eyes = FlapEyes(real, a.inputs, max_rate=a.max_rate, device=dev)
    cls = classes(real, a.inputs)
    names = sorted(cls.unique())
    cid = torch.tensor(cls.map({k: i for i, k in enumerate(names)}).to_numpy(), device=dev)
    csize = torch.bincount(cid, minlength=len(names)).float()
    target = torch.tensor([SET_POINTS.get(k, 0.0) for k in cls], device=dev)
    plastic = target > 0
    log_gain = torch.zeros(conn.n, device=dev)
    g = Game(a.batch, TRAINING, device=dev)
    seed = 20000
    g.reset(range(a.batch), range(seed, seed + a.batch))
    seed += a.batch
    pilot = Detours(a.batch, seed=5, device=dev)
    steps = round(8.0 / prm.dt)
    frames = round(a.window_ms / 8.0)
    win_s = frames * 8.0 / 1000.0
    keep = float(np.exp(-win_s / 1.0))
    r_ema = torch.zeros(conn.n, device=dev)
    total = a.fast_s + a.slow_s
    t_sim, last_log, t0, frame_i = 0.0, -1e9, time.time(), 0
    log = []
    while t_sim < total:
        counts = torch.zeros(conn.n, device=dev)
        for f in range(frames):
            if frame_i % 5 == 0:  # a decision every 40 ms
                g.flap(pilot(g) & ~g.done)
            frame_i += 1
            counts += brain.run(eyes.rates(g), steps).sum(1)
            g.advance(8)
            if g.done.any():
                ix = torch.nonzero(g.done).flatten().tolist()
                g.reset(ix, range(seed, seed + len(ix)))
                seed += len(ix)
        rate = counts / (a.batch * win_s)
        r_ema = rate if t_sim == 0 else keep * r_ema + (1 - keep) * rate
        eta = 0.25 if t_sim < a.fast_s else 0.08
        err = ((target - r_ema) / target.clamp(min=1e-6)).clamp(-1, 1)
        log_gain = torch.where(plastic, log_gain + eta * win_s * err, log_gain)
        log_gain.clamp_(np.log(a.min_gain), np.log(a.max_gain))
        brain.gain.copy_(log_gain.exp()[:, None])
        t_sim += win_s
        if t_sim - last_log >= 5.0 or t_sim >= total:
            last_log = t_sim
            by = torch.zeros(len(names), device=dev).index_add_(0, cid, r_ema) / csize
            gm = torch.zeros(len(names), device=dev).index_add_(0, cid, log_gain) / csize
            silent = torch.zeros(len(names), device=dev).index_add_(0, cid, (r_ema < 0.1).float()) / csize
            at_max = torch.zeros(len(names), device=dev).index_add_(0, cid, (log_gain >= np.log(a.max_gain) - 1e-3).float()) / csize
            row = {"t": round(t_sim, 1), "secs": round(time.time() - t0)}
            for i, k in enumerate(names):
                row[f"{k}_hz"] = round(float(by[i]), 2)
                row[f"{k}_gain"] = round(float(gm[i].exp()), 2)
                row[f"{k}_silent"] = round(float(silent[i]), 3)
                row[f"{k}_atmax"] = round(float(at_max[i]), 3)
            log.append(row)
            print(f"t {t_sim:6.1f} s ({row['secs']} s): " + ", ".join(
                f"{k} {row[k + '_hz']:.1f} Hz g{row[k + '_gain']:.2f} silent {row[k + '_silent']:.2f}" for k in names
                if k != "fixed"), flush=True)
    pd.DataFrame(log).to_csv(os.path.join(a.out, f"{a.wiring}_{a.inputs}_log.csv"), index=False)
    torch.save({"gain": log_gain.exp().cpu(), "args": vars(a), "classes": cls.to_numpy(), "rate": r_ema.cpu()},
               os.path.join(a.out, f"{a.wiring}_{a.inputs}.pt"))


if __name__ == "__main__":
    main()
