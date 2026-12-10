"""How fast does snes9x run Super Mario Kart here, headless, with FlyPlay's settings?

Milestone 1's timing gate. Each decision holds accelerate (B) plus a random turn for `--skip`
frames, keeps the last frame, crops the race view (the top half of the screen) and squashes it to
the fly's 32 x 32 grey image. Reports decisions per second for one process and several in parallel.

    uv run python smk/speed_check.py --decisions 2000 --workers 1,8,16
    uv run python smk/speed_check.py --state data/smk/states/mario-circuit-1.state

Without --state the game sits in its menus, which still times the emulator, though a race with
Mode 7 and sprites may cost more: time a race state once there is one.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from libretro import B, LEFT, RIGHT, Core, squash

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def run(args: tuple) -> tuple[int, float]:
    core_path, rom, state, decisions, skip, side, seed = args
    core = Core(core_path, rom)
    if state:
        with open(state, "rb") as f:
            core.load_state(f.read())
    else:
        core.run(0, frames=120, capture=False)  # past the boot logos
    rng = np.random.default_rng(seed)
    turns = (0, LEFT, RIGHT)
    start = time.perf_counter()
    for _ in range(decisions):
        core.run(B | turns[rng.integers(3)], frames=skip)
        grey = core.grey()
        squash(grey[: grey.shape[0] // 2], side)
    elapsed = time.perf_counter() - start
    core.close()
    return decisions, elapsed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", default=os.path.join(ROOT, "data", "smk", "snes9x_libretro.dll"))
    p.add_argument("--rom", default=os.path.join(ROOT, "data", "smk", "smk.sfc"))
    p.add_argument("--state", help="a save state to start from (a race in progress)")
    p.add_argument("--decisions", type=int, default=2000, help="per worker")
    p.add_argument("--skip", type=int, default=4, help="frames per decision")
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--workers", default="1,8,16", help="comma-separated process counts to try")
    a = p.parse_args()

    print(f"core {a.core}\nrom  {a.rom}\nstate {a.state or '(none: menus)'}; skip {a.skip}")
    for n in (int(w) for w in a.workers.split(",")):
        jobs = [(a.core, a.rom, a.state, a.decisions, a.skip, a.side, seed) for seed in range(n)]
        start = time.perf_counter()
        with mp.get_context("spawn").Pool(n) as pool:
            results = pool.map(run, jobs)
        wall = time.perf_counter() - start
        each = [d / t for d, t in results]
        total = sum(d for d, _ in results) / max(t for _, t in results)
        print(
            f"{n:3d} workers: {np.mean(each):7.1f} decisions/s each (min {min(each):.1f}), "
            f"{total:8.1f} in all, {total * a.skip:9.1f} frames/s; wall {wall:.1f} s incl. start-up"
        )


if __name__ == "__main__":
    main()
