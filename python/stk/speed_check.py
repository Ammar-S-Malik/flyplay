"""How fast does SuperTuxKart run here, rendering off screen, with FlyPlay's settings?

Each decision steps the race by --step seconds of game time with full acceleration and a random
steer, renders the kart's view at --size, and squashes it to the fly's 32 x 32 grey image.
Reports decisions per second for one process and several in parallel, and the distance driven,
so a broken race (kart not moving) shows up.

    uv run python stk/speed_check.py --decisions 500 --workers 1,8,16
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np

import game


def run(args: tuple) -> tuple[int, float, float, int]:
    track, decisions, step, size, side, seed = args
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    w, h = size
    pystk2.init(game.graphics(pystk2, w, h))
    config = pystk2.RaceConfig(track=track, num_kart=1, seed=seed, laps=99)
    config.step_size = step
    config.overlay = False  # no HUD: the fly sees only the road ahead
    config.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
    race = pystk2.Race(config)
    race.start()
    world = pystk2.WorldState()
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for _ in range(decisions):
        race.step(pystk2.Action(steer=float(rng.uniform(-0.3, 0.3)), acceleration=1.0))
        image = np.asarray(race.render_data[0].image)
        game.squash(image, side)
    elapsed = time.perf_counter() - start
    world.update()
    distance = float(world.karts[0].overall_distance)
    shape = image.shape
    race.stop()
    del race
    pystk2.clean()
    return decisions, elapsed, distance, shape


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="lighthouse")
    p.add_argument("--decisions", type=int, default=500, help="per worker")
    p.add_argument("--step", type=float, default=0.1, help="game seconds per decision")
    p.add_argument("--size", default="128x96", help="render size, WxH")
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--workers", default="1,8,16", help="comma-separated process counts to try")
    a = p.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))

    print(f"track {a.track}; {a.step} s per decision; render {size[0]} x {size[1]}")
    for n in (int(w) for w in a.workers.split(",")):
        jobs = [(a.track, a.decisions, a.step, size, a.side, seed) for seed in range(n)]
        start = time.perf_counter()
        with mp.get_context("spawn").Pool(n) as pool:
            results = pool.map(run, jobs)
        wall = time.perf_counter() - start
        each = [d / t for d, t, _, _ in results]
        total = sum(r[0] for r in results) / max(r[1] for r in results)
        dist = np.mean([r[2] for r in results])
        print(
            f"{n:3d} workers: {np.mean(each):7.1f} decisions/s each (min {min(each):.1f}), {total:8.1f} in all, "
            f"{total * a.step:6.1f} game s per s; {dist:.0f} m driven each; image {results[0][3]}; wall {wall:.0f} s"
        )


if __name__ == "__main__":
    main()
