"""Step B2: record the whole brain while the expert flies with detours, for linear probes (probe_fit.py).

8 games at once, each restarted when it crashes, flown by the expert aiming off-centre now and then
(game.Detours), so the fly is seen above, below and level with the gap. Each 40 ms decision gets 40 ms of
brain time (5 eye frames). Per decision it saves:
  groups   every neuron's rate pooled by (type, side), about 17,400 groups (float16)
  pixels   the ray-cast luminance of every eye column (the no-brain baseline), and its change since the last decision
  offset   the next gap's centre minus the fly's height (px; positive = gap below), the probes' target
  vy, flap, game   the fly's vertical speed, whether the pilot flapped, and which game (for held-out folds)

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/probe_record.py --wiring flywire \
      --gains results/flap/develop/flywire_photoreceptors.pt --out results/flap/probe/flywire_dev
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from develop import load_gains, wiring  # noqa: E402
from game import TRAINING, Detours, Game  # noqa: E402
from view import FlapEyes  # noqa: E402


def groups(cells):
    key = cells["type"].fillna("untyped").astype(str) + "_" + cells["side"].fillna("na").astype(str)
    names = sorted(key.unique())
    gid = key.map({k: i for i, k in enumerate(names)}).to_numpy()
    sc = cells.assign(key=key).groupby("key")["super_class"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "na")
    return names, gid, sc.reindex(names).to_numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wiring", default="flywire")
    p.add_argument("--gains", help="a develop.py .pt file; default: no development (gain 1)")
    p.add_argument("--inputs", default="photoreceptors")
    p.add_argument("--max-rate", type=float, default=60.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seconds", type=float, default=60.0, help="biological time per game slot")
    p.add_argument("--warm", type=float, default=200.0)
    p.add_argument("--gpu-share", type=float, default=0.35)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    torch.manual_seed(21)
    dev = "cuda"
    real = connectome.load()
    conn, wgain = wiring(real, a.wiring)
    prm = lif.Params()
    brain = lif.Brain(conn.matrix(prm.w_syn * wgain, dev), a.batch, prm)
    if a.gains:
        brain.gain.copy_(load_gains(a.gains, conn.n, dev))
    eyes = FlapEyes(real, a.inputs, max_rate=a.max_rate, device=dev)
    names, gid, sc = groups(real.cells)
    gid_t = torch.tensor(gid, device=dev)
    gsize = torch.bincount(gid_t).float()
    steps = round(8.0 / prm.dt)
    g = Game(a.batch, TRAINING, device=dev)
    seed = 40000  # probe layouts: not used in development (20000+) or testing (5000+)
    g.reset(range(a.batch), range(seed, seed + a.batch))
    seed += a.batch
    pilot = Detours(a.batch, seed=7, device=dev)
    for _ in range(round(a.warm / 8.0)):
        brain.run(eyes.rates(g), steps)
    G, P, D, Y, V, F, GM = [], [], [], [], [], [], []
    prev_lum = None
    n_dec = round(a.seconds * 1000 / 40.0)
    t0 = time.time()
    for d in range(n_dec):
        offset = (g.centres.gather(1, g.next_pipe()[:, None])[:, 0] - g.y).clone()
        vy = g.vy.clone()
        lum = eyes.luminance(g).mean(-1)  # what the eyes see at the decision (no change to the eyes' state)
        flap = g.flap(pilot(g) & ~g.done)
        acc = torch.zeros(len(names), a.batch, device=dev)
        for _ in range(5):
            counts = brain.run(eyes.rates(g), steps)
            acc.index_add_(0, gid_t, counts)
            g.advance(8)
        rates = (acc / gsize[:, None] * (1000.0 / 40.0)).T
        G.append(rates.half().cpu().numpy())
        P.append(lum.half().cpu().numpy())
        D.append((lum - (prev_lum if prev_lum is not None else lum)).half().cpu().numpy())
        prev_lum = lum
        Y.append(offset.cpu().numpy())
        V.append(vy.cpu().numpy())
        F.append(flap.cpu().numpy())
        GM.append(np.arange(a.batch))
        if g.done.any():
            ix = torch.nonzero(g.done).flatten().tolist()
            g.reset(ix, range(seed, seed + len(ix)))
            seed += len(ix)
        if d % 250 == 0:
            print(f"decision {d}/{n_dec} ({time.time() - t0:.0f} s), lives started {seed - 40000}", flush=True)
    np.savez_compressed(os.path.join(a.out, "probe.npz"), groups=np.concatenate(G), pixels=np.concatenate(P),
                        dpixels=np.concatenate(D), offset=np.concatenate(Y), vy=np.concatenate(V),
                        flap=np.concatenate(F), game=np.concatenate(GM),
                        t=np.repeat(np.arange(n_dec), a.batch),
                        names=np.array(names), super_class=np.array(sc, dtype=str))
    print(f"wrote {a.out}/probe.npz: {n_dec * a.batch} decisions, {seed - 40000} lives", flush=True)


if __name__ == "__main__":
    main()
