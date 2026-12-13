"""Step A3, closed loop: the untrained brain flies the game through DNg02 alone.

Each 40 ms decision gets 40 ms of brain time (5 eye frames of 8 ms). The decision reads the summed spike
count of all DNg02 cells (Namiki et al. 2022: they set wing-stroke amplitude by a population code).

Calibration (no reading of the score): while the scripted expert flies --cal-lives lives for --cal-s
seconds, record DNg02's count per decision. The threshold is set so DNg02 is above it on the same fraction
of decisions as the expert flaps: the fly then flaps about as often as a good player.

Then 30 lives per wiring and reading:
  bio       flap when DNg02 is above the threshold (more wing power, flap)
  opposite  flap when it is below
and the baselines that need no brain: the expert, the best blind rhythm and random flapping at the
expert's rate. Scores and per-life details go to --out.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/dng02_fly.py --out results/flap/dng02
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from game import TRAINING, Game, expert  # noqa: E402
from view import FlapEyes  # noqa: E402

FRAMES_PER_DECISION = 5  # 8 ms each


def wiring(real, name: str):
    base, _, gain = name.partition("x")
    conn = real if base == "flywire" else real.shuffled(1000 + int(base.removeprefix("shuffle")))
    return conn, (float(gain) if gain else 1.0)


def run_lives(brain, eyes, dng02, n: int, seeds, policy, max_s: float, warm_ms: float, steps: int, dev):
    """Play n lives at once; policy(game, dng02_counts) -> flap mask. Returns (game, per-decision DNg02 counts, flaps)."""
    g = Game(n, TRAINING, device=dev)
    g.reset(range(n), seeds)
    g.r = TRAINING.__class__(**{**TRAINING.__dict__, "cap_ms": max_s * 1000.0})
    brain.reset()
    eyes.reset()
    for _ in range(round(warm_ms / 8.0)):  # let the brain settle on the first view
        brain.run(eyes.rates(g), steps)
    log_c, log_f = [], []
    while not g.done.all():
        cnt = torch.zeros(n, device=dev)
        for _ in range(FRAMES_PER_DECISION):
            counts = brain.run(eyes.rates(g), steps)
            cnt += counts[dng02].sum(0)
            g.advance(8)
        live = ~g.done
        want = policy(g, cnt)
        did = g.flap(want & live)
        log_c.append(torch.where(live, cnt, torch.nan).cpu().numpy())
        log_f.append((did & live).cpu().numpy())
    return g, np.array(log_c), np.array(log_f)


def stats(s: np.ndarray) -> dict:
    return dict(mean=float(s.mean()), median=float(np.median(s)), best=float(s.max()),
                at_cap=int((s >= 79).sum()), at_zero=int((s == 0).sum()), scores=s.astype(int).tolist())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wirings", default="flywire,shuffle0x2")
    p.add_argument("--inputs", default="t4t5")
    p.add_argument("--max-rate", type=float, default=20.0)
    p.add_argument("--lives", type=int, default=30)
    p.add_argument("--cal-lives", type=int, default=8)
    p.add_argument("--cal-s", type=float, default=15.0)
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
    steps = round(8.0 / prm.dt)
    dng02 = torch.tensor(real.of_type("DNg02_.*"), device=dev)
    eyes = FlapEyes(real, a.inputs, max_rate=a.max_rate, flip_h=a.flip_h, device=dev)
    test_seeds = list(range(5000, 5000 + a.lives))
    results = {"args": vars(a), "dng02_cells": int(len(dng02))}

    # Baselines without a brain.
    gen = torch.Generator(device=dev).manual_seed(2)
    g = Game(a.lives, TRAINING, device=dev)
    g.reset(range(a.lives), test_seeds)
    flaps = decisions = 0
    while not g.done.all():
        live = ~g.done
        did = g.flap(expert(g) & live)
        flaps += int(did.sum())
        decisions += int(live.sum())
        g.advance(40)
    results["expert"] = stats(g.score.cpu().numpy())
    flap_frac = flaps / decisions
    results["expert_flap_fraction"] = flap_frac
    g.reset(range(a.lives), test_seeds)
    while not g.done.all():
        g.step(torch.rand(a.lives, generator=gen, device=dev) < flap_frac)
    results["random_at_expert_rate"] = stats(g.score.cpu().numpy())
    best = None
    for k in range(2, 22):
        g.reset(range(a.lives), test_seeds)
        while not g.done.all():
            g.step(((g.t / 40).round() % k == 0))
        s = g.score.cpu().numpy()
        if best is None or s.mean() > best[1]["mean"]:
            best = (k, stats(s))
    results["blind_rhythm"] = {"every": best[0], **best[1]}
    print(f"expert {results['expert']['mean']:.1f} (flaps on {flap_frac:.3f} of decisions), "
          f"random {results['random_at_expert_rate']['mean']:.1f}, blind every {best[0]}: {best[1]['mean']:.1f}", flush=True)

    for wname in a.wirings.split(","):
        conn, gain = wiring(real, wname)
        t0 = time.time()
        brain = lif.Brain(conn.matrix(prm.w_syn * gain, dev), max(a.lives, a.cal_lives), prm)
        # Calibrate on the expert's flights (pad the batch to the brain's size).
        n = max(a.lives, a.cal_lives)
        _, cal, _ = run_lives(brain, eyes, dng02, n, list(range(9000, 9000 + n)),
                              lambda g, c: expert(g), a.cal_s, a.warm, steps, dev)
        cal = cal[:, :a.cal_lives]
        vals = cal[np.isfinite(cal)]
        thr = float(np.quantile(vals, 1 - flap_frac))
        r = {"threshold": thr, "cal_mean_count": float(vals.mean()), "cal_frac_zero": float((vals == 0).mean()),
             "cal_rate_hz_per_cell": float(vals.mean() / len(dng02) / 0.04)}
        print(f"{wname}: DNg02 count per decision under the expert: mean {vals.mean():.2f} "
              f"({r['cal_rate_hz_per_cell']:.1f} Hz per cell), zero on {r['cal_frac_zero']:.2f}, threshold {thr:.2f}",
              flush=True)
        # Ties at the threshold (common with small counts) flap with the probability that keeps the rate right.
        above = float((vals > thr).mean())
        at = float((vals == thr).mean())
        p_tie = float(np.clip((flap_frac - above) / at, 0, 1)) if at > 0 else 0.0
        below = float((vals < thr).mean())
        p_tie_opp = float(np.clip((flap_frac - below) / at, 0, 1)) if at > 0 else 0.0
        tie_gen = torch.Generator(device=dev).manual_seed(3)

        def reading(sign):
            def pol(g, c):
                tie = (c == thr) & (torch.rand(c.shape, generator=tie_gen, device=dev) < (p_tie if sign > 0 else p_tie_opp))
                return (c > thr if sign > 0 else c < thr) | tie
            return pol

        for name, sign in (("bio", 1), ("opposite", -1)):
            gm, cl, fl = run_lives(brain, eyes, dng02, a.lives, test_seeds, reading(sign), 120.0, a.warm, steps, dev)
            st = stats(gm.score.cpu().numpy())
            st["flap_fraction"] = float(fl.sum() / max(1, np.isfinite(cl).sum()))
            st["mean_count"] = float(np.nanmean(cl))
            r[name] = st
            print(f"  {name:<8} mean {st['mean']:.2f}  median {st['median']:.1f}  best {st['best']:.0f}  "
                  f"at zero {st['at_zero']}  ({time.time() - t0:.0f} s)", flush=True)
        results[wname] = r
        del brain
        torch.cuda.empty_cache()
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
