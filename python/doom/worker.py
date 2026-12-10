"""A ViZDoom game worker for FlyPlay's Rust side (crates/doom).

Runs games and talks binary over stdin/stdout. Rust starts one worker
per game: several ViZDoom games in one process slow each other down
about 100-fold, so the games run in parallel across processes instead.

Start-up: the worker writes b"FLYDOOM1" once every game is ready.

Commands (little-endian):
    b"R" u32 game, u64 seed   new episode in one game; reply: 1 record
    b"S" i8 turn * games      one decision for every game; reply: 1 record each
    b"Q"                      quit

Record: f32 reward, u8 flags (1 picked up health, 2 died, 4 episode over),
then side*side grey bytes (row-major; zeros once the episode is over).

A turn is -1 left, 0 straight, 1 right. With --forward, every turn also
moves forward, so the fly walks unless it is turning, and still walks while it turns.
"""

import argparse
import os
import struct
import sys

import numpy as np
import vizdoom as vzd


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
    game.set_seed(seed)
    game.init()
    return game


def to_eye(frame: np.ndarray, side: int) -> bytes:
    """Squash the whole frame to side x side by block averaging."""
    h, w = frame.shape
    ys = np.linspace(0, h, side + 1).astype(int)
    xs = np.linspace(0, w, side + 1).astype(int)
    rows = np.add.reduceat(frame.astype(np.float32), ys[:-1], axis=0)
    blocks = np.add.reduceat(rows, xs[:-1], axis=1) / np.outer(np.diff(ys), np.diff(xs))
    return np.rint(blocks).astype(np.uint8).tobytes()


def actions(game: vzd.DoomGame, forward: bool) -> dict:
    """Button vectors for turns -1, 0 and 1."""
    buttons = list(game.get_available_buttons())

    def press(*names):
        v = [0] * len(buttons)
        for n in names:
            b = getattr(vzd.Button, n)
            if b in buttons:
                v[buttons.index(b)] = 1
        return v

    fwd = ("MOVE_FORWARD",) if forward else ()
    return {-1: press("TURN_LEFT", *fwd), 0: press(*fwd), 1: press("TURN_RIGHT", *fwd)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default="health_gathering")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--skip", type=int, default=4)
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--forward", action="store_true")
    p.add_argument("--mirror", action="store_true", help="flip images left to right (a control: does steering follow what the fly sees?)")
    a = p.parse_args()

    if sys.platform == "win32":
        # Windows wakes sleeping threads on a 15.6 ms timer by default. ViZDoom waits
        # with short sleeps when its game is idle, so each decision that follows a
        # pause (while the brain thinks) cost about 20 ms. Ask for 1 ms timing.
        import ctypes

        ctypes.WinDLL("winmm").timeBeginPeriod(1)

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    games = [make_game(a.scenario, i) for i in range(a.games)]
    acts = actions(games[0], a.forward)
    blank = bytes(a.side * a.side)
    health = vzd.GameVariable.HEALTH

    def image(g: vzd.DoomGame) -> bytes:
        if g.is_episode_finished():
            return blank
        frame = g.get_state().screen_buffer
        return to_eye(frame[:, ::-1] if a.mirror else frame, a.side)

    def read(n: int) -> bytes:
        b = inp.read(n)
        if len(b) != n:
            sys.exit(0)  # Rust closed the pipe
        return b

    out.write(b"FLYDOOM1")
    out.flush()
    while True:
        op = read(1)
        if op == b"R":
            i, seed = struct.unpack("<IQ", read(12))
            g = games[i]
            g.set_seed(seed % 2**31)
            g.new_episode()
            out.write(struct.pack("<fB", 0.0, 0) + image(g))
        elif op == b"S":
            turns = struct.unpack(f"<{a.games}b", read(a.games))
            for g, t in zip(games, turns):
                if g.is_episode_finished():
                    out.write(struct.pack("<fB", 0.0, 4) + blank)
                    continue
                before = g.get_game_variable(health)
                reward = g.make_action(acts[max(-1, min(1, t))], a.skip)
                done = g.is_episode_finished()
                flags = 0
                if not done and g.get_game_variable(health) > before:
                    flags |= 1
                if g.is_player_dead():
                    flags |= 2
                if done:
                    flags |= 4
                out.write(struct.pack("<fB", reward, flags) + image(g))
        elif op == b"Q":
            break
        else:
            sys.exit(f"worker: unknown command {op!r}")
        out.flush()
    for g in games:
        g.close()


if __name__ == "__main__":
    main()
