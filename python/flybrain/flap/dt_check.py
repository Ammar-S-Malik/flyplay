"""Step C: does a larger brain time step give the same firing? (plan section 6)

The developed FlyWire brain watches the same expert flight (same layouts, same pilot) at dt 0.1, 0.25 and 0.5 ms.
For VPN and descending types (pooled by type and side) we compare each step's rates with 0.1 ms: the ratio of
mean rates and the correlation across types. A larger step is usable if both classes stay within 10%.

  python flap/dt_check.py --gains results/flap/develop/flywire_photoreceptors.pt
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
from develop import load_gains  # noqa: E402
from game import TRAINING, Game, expert  # noqa: E402
from probe_record import groups  # noqa: E402
from view import FlapEyes  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gains", required=True)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--dts", default="0.1,0.25,0.5")
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    dev = "cuda"
    real = connectome.load()
    eyes = FlapEyes(real, "photoreceptors", max_rate=60.0, device=dev)
    names, gid, sc = groups(real.cells.reset_index(drop=True))
    gid_t = torch.tensor(gid, device=dev)
    gsize = torch.bincount(gid_t).float()
    res = {}
    for dt in [float(x) for x in a.dts.split(",")]:
        torch.manual_seed(5)
        prm = lif.Params(dt=dt)
        brain = lif.Brain(real.matrix(prm.w_syn, dev), a.batch, prm)
        brain.gain.copy_(load_gains(a.gains, real.n, dev))
        steps = round(8.0 / dt)
        g = Game(a.batch, TRAINING, device=dev)
        g.reset(range(a.batch), range(70000, 70000 + a.batch))
        eyes.reset()
        for _ in range(250):  # 2 s warm-up
            brain.run(eyes.rates(g), steps)
        acc = torch.zeros(len(names), device=dev)
        t0 = time.time()
        n = round(a.seconds / 0.008)
        for f in range(n):
            if f % 5 == 0:
                g.flap(expert(g) & ~g.done)
            c = brain.run(eyes.rates(g), steps)
            acc.index_add_(0, gid_t, c.sum(1))
            g.advance(8)
            if g.done.any():
                ix = torch.nonzero(g.done).flatten().tolist()
                g.reset(ix, [70100 + i for i in ix])
        torch.cuda.synchronize()
        el = time.time() - t0
        rate = (acc / gsize / a.batch / a.seconds).cpu().numpy()
        res[dt] = rate
        print(f"dt {dt} ms: {el / (a.seconds / 0.04):.3f} s per 40 ms decision for {a.batch} brains", flush=True)
        del brain
        torch.cuda.empty_cache()
    base = res[min(res)]
    for cls in ("visual_projection", "descending", "central", "optic"):
        m = sc == cls
        for dt, r in res.items():
            if dt == min(res):
                continue
            ok = m & (base > 0.5)
            ratio = r[m].mean() / base[m].mean()
            corr = np.corrcoef(np.log1p(base[ok]), np.log1p(r[ok]))[0, 1]
            print(f"{cls:18s} dt {dt}: mean rate {base[m].mean():5.2f} -> {r[m].mean():5.2f} Hz (ratio {ratio:.2f}), "
                  f"type correlation {corr:.3f}", flush=True)


if __name__ == "__main__":
    main()
