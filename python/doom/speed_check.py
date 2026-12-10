"""How fast does ViZDoom run here, headless, with FlyPlay's settings?

Plays a scenario with random moves (turn left, turn right, forward) and
reports decisions per second and game tics per second, for one process
and for several in parallel. Each decision includes shrinking the frame
to the 32 x 32 grey image the fly's eyes take.

    uv run python doom/speed_check.py --decisions 2000 --workers 1,4,8
"""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import vizdoom as vzd

SIDE = 32


def make_game(scenario: str, seed: int) -> vzd.DoomGame:
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, f"{scenario}.cfg"))
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_render_hud(False)
    game.set_render_crosshair(False)
    game.set_render_weapon(False)
    game.set_render_particles(False)
    game.set_render_effects_sprites(False)
    game.set_seed(seed)
    game.init()
    return game


def shrink(frame: np.ndarray) -> np.ndarray:
    """Crop the centre square of a grey frame and average it down to SIDE x SIDE, values 0..1."""
    h, w = frame.shape
    x0 = (w - h) // 2
    square = frame[:, x0 : x0 + h].astype(np.float32)
    edges = np.linspace(0, h, SIDE + 1).astype(int)[:-1]
    rows = np.add.reduceat(square, edges, axis=0)
    blocks = np.add.reduceat(rows, edges, axis=1)
    counts = np.diff(np.append(edges, h))
    return blocks / np.outer(counts, counts) / 255.0


def run(args: tuple) -> tuple:
    scenario, seed, decisions, skip = args
    game = make_game(scenario, seed)
    actions = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    rng = np.random.default_rng(seed)
    game.new_episode()
    episodes, tics = 1, 0
    start = time.perf_counter()
    for _ in range(decisions):
        if game.is_episode_finished():
            game.new_episode()
            episodes += 1
        state = game.get_state()
        shrink(state.screen_buffer)
        game.make_action(actions[rng.integers(3)], skip)
        tics += skip
    elapsed = time.perf_counter() - start
    game.close()
    return decisions, tics, elapsed, episodes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default="health_gathering")
    p.add_argument("--decisions", type=int, default=2000, help="decisions per worker")
    p.add_argument("--skip", type=int, default=4, help="game tics per decision")
    p.add_argument("--workers", default="1,4,8", help="comma-separated process counts")
    a = p.parse_args()

    print(f"{a.scenario}, 160x120 grey -> {SIDE}x{SIDE}, frame skip {a.skip}, {os.cpu_count()} logical CPUs")
    print(f"{'workers':>7} {'decisions/s':>12} {'tics/s':>10} {'per worker':>11} {'start-up s':>10} {'episodes':>9}")
    for n in (int(x) for x in a.workers.split(",")):
        jobs = [(a.scenario, 1000 + i, a.decisions, a.skip) for i in range(n)]
        start = time.perf_counter()
        with mp.Pool(n) as pool:
            results = pool.map(run, jobs)
        wall = time.perf_counter() - start
        # Workers run side by side, so the steady total is the sum of their rates.
        # Start-up (process launch and game init) is reported separately.
        total = sum(r[0] / r[2] for r in results)
        startup = wall - max(r[2] for r in results)
        episodes = sum(r[3] for r in results)
        print(f"{n:>7} {total:>12.0f} {total * a.skip:>10.0f} {total / n:>11.0f} {startup:>10.1f} {episodes:>9}")


if __name__ == "__main__":
    main()
