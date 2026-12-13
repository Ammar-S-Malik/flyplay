"""Step A2, open loop: does the untrained brain's output depend on whether the gap is above or below the fly?

The fly is held at a fixed height relative to the next gap's centre (offsets of -60, 0 and +60 px: above,
level with, below) while the pillars scroll past as in the game, for --ms of biological time. Each
(offset, layout) runs on its own brain copy. Rates of every descending-neuron type (pooled over both sides),
DNg02 summed over all its cells, and the visual projection neurons are recorded over the last --ms - --warm ms.

For each wiring it writes per-brain rates to --out/<wiring>_r<rate>.csv and prints:
  - DNg02's mean rate above / level / below, and Welch's t for below vs above
  - how many descending types differ between below and above at |t| > 4 (with only --layouts copies per
    condition, a t this size is rare by chance across ~600 types)

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/open_loop.py --out results/flap/open_loop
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
from game import TRAINING, Game  # noqa: E402
from view import FlapEyes  # noqa: E402

OFFSETS = (-60.0, 0.0, 60.0)  # fly y minus gap centre: negative = fly above the gap


def groups(conn, dev):
    """Index tensors and names: descending neurons by type (both sides), DNg02 as one group, and VPNs by type."""
    c = conn.cells
    out = {}
    for sc, prefix in (("descending", "DN:"), ("visual_projection", "VPN:")):
        d = c[c["super_class"].eq(sc)]
        for t, ix in d.groupby(d["type"].fillna("untyped").astype(str)).groups.items():
            out[prefix + t] = np.asarray(ix)
    out["DNg02 (all)"] = conn.of_type("DNg02_.*")
    names = list(out)
    gid = np.concatenate([np.full(len(out[k]), i) for i, k in enumerate(names)])
    idx = np.concatenate([out[k] for k in names])
    return names, torch.tensor(idx, device=dev), torch.tensor(gid, device=dev), \
        torch.bincount(torch.tensor(gid, device=dev)).float()


def welch(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    s = np.sqrt(va + vb)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wirings", default="flywire,shuffle0x2,shuffle1x2",
                   help="flywire or shuffle<k>, each optionally x<gain>")
    p.add_argument("--inputs", default="t4t5")
    p.add_argument("--max-rates", default="10,20,50")
    p.add_argument("--layouts", type=int, default=6)
    p.add_argument("--ms", type=float, default=1000.0)
    p.add_argument("--warm", type=float, default=200.0)
    p.add_argument("--flip-h", action="store_true")
    p.add_argument("--gpu-share", type=float, default=0.35)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    torch.manual_seed(1)
    dev = "cuda"
    real = connectome.load()
    prm = lif.Params()
    names, gidx, ggid, gsize = groups(real, dev)
    frame_steps = round(8.0 / prm.dt)
    conds = [(o, s) for o in OFFSETS for s in range(a.layouts)]
    b = len(conds)
    summary = []
    for wname in a.wirings.split(","):
        base, _, gain = wname.partition("x")
        gain = float(gain) if gain else 1.0
        conn = real if base == "flywire" else real.shuffled(1000 + int(base.removeprefix("shuffle")))
        brain = lif.Brain(conn.matrix(prm.w_syn * gain, dev), b, prm)
        for rate in (float(r) for r in a.max_rates.split(",")):
            t0 = time.time()
            eyes = FlapEyes(real, a.inputs, max_rate=rate, flip_h=a.flip_h, device=dev)
            g = Game(b, TRAINING, device=dev)
            g.reset(range(b), [100 + s for _, s in conds])
            g.t[:] = 1000.0  # start with the first pillar in view
            off = torch.tensor([o for o, _ in conds], device=dev)
            brain.reset()
            acc = torch.zeros(len(names), b, device=dev)
            n_frames = round(a.ms / 8.0)
            warm_frames = round(a.warm / 8.0)
            for f in range(n_frames):
                c = g.centres.gather(1, g.next_pipe()[:, None])[:, 0]
                g.y = c + off
                counts = brain.run(eyes.rates(g), frame_steps)
                g.t += 8.0
                if f >= warm_frames:
                    acc.index_add_(0, ggid, counts[gidx])
            ms = (n_frames - warm_frames) * 8.0
            hz = (acc / gsize[:, None] * (1000.0 / ms)).T.cpu().numpy()  # b x groups
            df = pd.DataFrame(hz, columns=names)
            df.insert(0, "offset", [o for o, _ in conds])
            df.insert(1, "layout", [s for _, s in conds])
            df.to_csv(os.path.join(a.out, f"{wname}_r{rate:g}.csv"), index=False)
            above, level, below = (df[df.offset == o] for o in OFFSETS)
            dn = [k for k in names if k.startswith("DN:")]
            vpn = [k for k in names if k.startswith("VPN:")]
            ts_dn = [welch(below[k].to_numpy(), above[k].to_numpy()) for k in dn]
            ts_vpn = [welch(below[k].to_numpy(), above[k].to_numpy()) for k in vpn]
            k = "DNg02 (all)"
            row = dict(wiring=wname, rate=rate,
                       dng02_above=above[k].mean(), dng02_level=level[k].mean(), dng02_below=below[k].mean(),
                       dng02_t=welch(below[k].to_numpy(), above[k].to_numpy()),
                       dn_types_firing=int((df[dn].mean() > 0.5).sum()), dn_types=len(dn),
                       dn_types_t4=int(np.sum(np.abs(ts_dn) > 4)),
                       vpn_types_firing=int((df[vpn].mean() > 0.5).sum()), vpn_types=len(vpn),
                       vpn_types_t4=int(np.sum(np.abs(ts_vpn) > 4)),
                       secs=round(time.time() - t0))
            summary.append(row)
            print(", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        del brain
        torch.cuda.empty_cache()
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
