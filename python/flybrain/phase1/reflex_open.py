"""Phase 1, open loop: does contrast on one eye move the steering descending neurons, and does it need FlyWire's wiring?

A batch of stimuli on the 32 x 24 view (both eyes, as eyes.py maps them), each run on its own copy of
the brain for --ms of biological time after --warm ms of blank grey:
  blank              uniform grey
  L_static/R_static  high-contrast vertical stripes on one half of the frame
  L_out/L_in, R_out/R_in   the stripes drifting outward (front to back) or inward on one half
  both_out           both halves drifting outward (the optic flow of driving forward)
For each input population (photoreceptors, lamina L1/L2, or T4/T5 directly) and each wiring (FlyWire,
and --shuffles controls with the same edges' postsynaptic ends permuted), it writes every
descending group's rate per stimulus to --out/open.csv. Each of --max-rates (the input ceiling, Hz)
runs as extra batch columns, to find the range where the descending neurons respond without saturating.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/phase1/reflex_open.py --out results/phase1
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from eyes import INPUT_SETS, Eyes  # noqa: E402
from readout import Readout, steer_index  # noqa: E402

W, H = 32, 24
STIMULI = ["blank", "L_static", "R_static", "L_out", "L_in", "R_out", "R_in", "both_out"]


def frame(stim: str, t_ms: float, period: int = 8, speed: float = 40.0) -> np.ndarray:
    """The stimulus at time t: grey 0.5, or stripes of `period` pixels drifting at `speed` pixels/s."""
    img = np.full((H, W), 0.5, np.float32)
    if stim == "blank":
        return img
    x = np.arange(W, dtype=np.float32)
    shift = 0.0 if stim.endswith("static") else speed * t_ms / 1000.0
    # Outward: away from the frame's centre line, i.e. rightward on the right half, leftward on the left.
    outward_dir = {"L": -1.0, "R": 1.0}
    halves = ["L", "R"] if stim == "both_out" else [stim[0]]
    for side in halves:
        d = outward_dir[side] * (1.0 if stim.endswith("out") else -1.0)
        stripes = (np.sin(2 * np.pi * (x - d * shift) / period) > 0).astype(np.float32)
        cols = slice(0, W // 2) if side == "L" else slice(W // 2, W)
        img[:, cols] = stripes[None, cols]
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--inputs", default="photoreceptors,lamina,t4t5")
    p.add_argument("--shuffles", type=int, default=3)
    p.add_argument("--wirings", help="comma-separated wirings to run instead (flywire, shuffle<k>)")
    p.add_argument("--gains", default="1", help="comma-separated synaptic gains: each multiplies every weight")
    p.add_argument("--warm", type=float, default=100.0)
    p.add_argument("--ms", type=float, default=1000.0)
    p.add_argument("--frame-ms", type=float, default=10.0, help="stimulus update interval")
    p.add_argument("--max-rates", default="150", help="comma-separated: each input rate ceiling runs as its own batch columns")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gpu-share", type=float, default=0.35)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    dev = "cuda"
    real = connectome.load()
    prm = lif.Params()
    ro = Readout(real)
    rows = []
    names = a.wirings.split(",") if a.wirings else ["flywire"] + [f"shuffle{s}" for s in range(a.shuffles)]
    wirings = [(f"{w}" + (f"x{gain:g}" if gain != 1 else ""), w, gain)
               for w in names for gain in (float(g) for g in a.gains.split(","))]
    per = round(a.frame_ms / prm.dt)
    for wname, w, gain in wirings:
        conn = real if w == "flywire" else real.shuffled(1000 + int(w.removeprefix("shuffle")))
        rates = [float(v) for v in a.max_rates.split(",")]
        combos = [(r, s) for r in rates for s in STIMULI]
        brain = lif.Brain(conn.matrix(prm.w_syn * gain, dev), len(combos), prm)
        scale = torch.tensor([r for r, _ in combos], device=dev)
        for inp in a.inputs.split(","):
            t0 = time.time()
            torch.manual_seed(a.seed)
            eyes = Eyes(real, inp, (W, H), 1.0, device=dev)
            brain.reset()
            eyes.reset()
            blank = torch.tensor(np.stack([frame("blank", 0)] * len(combos)), device=dev)
            for _ in range(round(a.warm / a.frame_ms)):
                brain.run(eyes.rates(blank) * scale, per)
            counts = torch.zeros(real.n, len(combos), device=dev)
            for k in range(round(a.ms / a.frame_ms)):
                imgs = torch.tensor(np.stack([frame(s, k * a.frame_ms) for _, s in combos]), device=dev)
                counts += brain.run(eyes.rates(imgs) * scale, per)
            r = ro.rates(counts, a.ms)
            si, sg = steer_index(r), steer_index(r, "DNg13")
            active = (counts > 0).float().mean(0).cpu().numpy()
            for j, (rate, s) in enumerate(combos):
                row = {"wiring": wname, "inputs": inp, "max_rate": rate, "stimulus": s, "steer_DNa02": si[j],
                       "steer_DNg13": sg[j], "frac_active": active[j]}
                row.update({k: v[j] for k, v in r.items()})
                rows.append(row)
            print(f"{wname} {inp}: {time.time() - t0:.0f} s", flush=True)
        del brain
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "open.csv"), index=False)


if __name__ == "__main__":
    main()
