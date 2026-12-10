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
import time

import numpy as np
import vizdoom as vzd


# Colour to grey for the fly: BT.709 luminance. Fitted against ViZDoom's own GRAY8 frames these
# weights come out at 0.23 / 0.70 / 0.07, and the eye images then differ by about 1.6 grey levels.
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def make_game(
    scenario: str, seed: int, res: str = "160x120", color: bool = False, visible: bool = False, delta: bool = False
) -> vzd.DoomGame:
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, f"{scenario}.cfg"))
    if delta:
        # Exact turning, in degrees per tic (positive turns right), for proportional steering.
        game.add_available_button(vzd.Button.TURN_LEFT_RIGHT_DELTA, 180)
    game.set_screen_resolution(getattr(vzd.ScreenResolution, f"RES_{res.upper()}"))
    game.set_screen_format(vzd.ScreenFormat.RGB24 if color else vzd.ScreenFormat.GRAY8)
    game.set_window_visible(visible)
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


def grey(frame: np.ndarray) -> np.ndarray:
    """The grey image the fly sees, from a GRAY8 or RGB24 frame."""
    return frame if frame.ndim == 2 else frame.astype(np.float32) @ LUMA


class Pacer:
    """Sleep so the game runs at Doom's own 35 tics per second."""

    def __init__(self) -> None:
        self.t = time.perf_counter()

    def tic(self) -> None:
        self.t += 1 / 35
        wait = self.t - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        else:
            self.t = time.perf_counter()  # fell behind (the brain was slow): don't rush to catch up


class Recorder:
    """Records one game for the demo video: every tic's frame, health, and the fly's eye images.

    - game.mp4: the colour view, 35 frames per second;
    - tics.csv: per frame, the decision it belongs to and the health;
    - eye.bin: per decision, the exact 32 x 32 grey image the fly decided on.
    """

    def __init__(self, folder: str, res: str) -> None:
        import imageio_ffmpeg

        os.makedirs(folder, exist_ok=True)
        w, h = (int(v) for v in res.lower().split("x"))
        self.size = (w, h)
        self.video = imageio_ffmpeg.write_frames(
            os.path.join(folder, "game.mp4"), (w, h), fps=35, quality=7, macro_block_size=8
        )
        self.video.send(None)
        self.tics = open(os.path.join(folder, "tics.csv"), "w")
        self.tics.write("frame,decision,health\n")
        self.eyes = open(os.path.join(folder, "eye.bin"), "wb")
        self.n, self.decision = 0, 0

    def start(self, g: vzd.DoomGame, eye: bytes) -> None:
        self.n, self.decision = 0, 0
        self.eyes.write(eye)
        self.frame(g)

    def frame(self, g: vzd.DoomGame) -> None:
        buf = g.get_state().screen_buffer
        if buf.ndim == 2:
            buf = np.repeat(buf[..., None], 3, axis=2)
        self.video.send(np.ascontiguousarray(buf).tobytes())
        health = g.get_game_variable(vzd.GameVariable.HEALTH)
        self.tics.write(f"{self.n},{self.decision},{health:g}\n")
        self.n += 1

    def decided(self, eye: bytes) -> None:
        self.decision += 1
        self.eyes.write(eye)

    def close(self) -> None:
        self.video.close()
        self.tics.close()
        self.eyes.close()


def actions(game: vzd.DoomGame, forward: bool, turn_degrees: float = 0.0):
    """A function from a turn (negative left, positive right) to a button vector.

    With `turn_degrees` 0, any left turn presses TURN_LEFT and any right turn TURN_RIGHT.
    Above 0, a turn of strength t (up to 127) turns t / 127 x turn_degrees per tic.
    """
    buttons = list(game.get_available_buttons())

    def press(*names, delta: float = 0.0):
        v = [0.0] * len(buttons)
        for n in names:
            b = getattr(vzd.Button, n)
            if b in buttons:
                v[buttons.index(b)] = 1
        if delta:
            v[buttons.index(vzd.Button.TURN_LEFT_RIGHT_DELTA)] = delta
        return v

    fwd = ("MOVE_FORWARD",) if forward else ()
    if turn_degrees > 0:
        return lambda t: press(*fwd, delta=max(-127, min(127, t)) / 127 * turn_degrees)
    table = {-1: press("TURN_LEFT", *fwd), 0: press(*fwd), 1: press("TURN_RIGHT", *fwd)}
    return lambda t: table[(t > 0) - (t < 0)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default="health_gathering")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--skip", type=int, default=4)
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--forward", action="store_true")
    p.add_argument("--mirror", action="store_true", help="flip images left to right (a control: does steering follow what the fly sees?)")
    # Demo options (flyplay watch). The fly still gets the same 32 x 32 grey image.
    p.add_argument("--res", default="160x120", help="render resolution, e.g. 640x480")
    p.add_argument("--color", action="store_true", help="render in colour (the fly sees it in grey)")
    p.add_argument("--visible", action="store_true", help="show the game window")
    p.add_argument("--realtime", action="store_true", help="pace the game at 35 tics per second")
    p.add_argument("--turn-degrees", type=float, default=0.0, help="proportional turning: degrees per tic at full strength")
    p.add_argument("--record", help="folder to record game 0 into: game.mp4 (every tic), tics.csv, eye.bin")
    a = p.parse_args()

    if sys.platform == "win32":
        # Windows wakes sleeping threads on a 15.6 ms timer by default. ViZDoom waits
        # with short sleeps when its game is idle, so each decision that follows a
        # pause (while the brain thinks) cost about 20 ms. Ask for 1 ms timing.
        import ctypes

        ctypes.WinDLL("winmm").timeBeginPeriod(1)

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    games = [make_game(a.scenario, i, a.res, a.color, a.visible, a.turn_degrees > 0) for i in range(a.games)]
    acts = actions(games[0], a.forward, a.turn_degrees)
    blank = bytes(a.side * a.side)
    health = vzd.GameVariable.HEALTH

    def image(g: vzd.DoomGame) -> bytes:
        if g.is_episode_finished():
            return blank
        frame = grey(g.get_state().screen_buffer)
        return to_eye(frame[:, ::-1] if a.mirror else frame, a.side)

    rec = Recorder(a.record, a.res) if a.record else None
    pace = Pacer() if a.realtime else None

    def act(g: vzd.DoomGame, action: list, first: bool) -> float:
        """Hold `action` for `skip` tics. Tic by tic when recording or pacing, which plays the same."""
        if rec is None and pace is None:
            return g.make_action(action, a.skip)
        reward = 0.0
        g.set_action(action)
        for _ in range(a.skip):
            g.advance_action(1, True)
            reward += g.get_last_reward()
            if pace:
                pace.tic()
            if g.is_episode_finished():
                break
            if rec and first:
                rec.frame(g)
        return reward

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
            eye = image(g)
            if rec and i == 0:
                rec.start(g, eye)
            out.write(struct.pack("<fB", 0.0, 0) + eye)
        elif op == b"S":
            turns = struct.unpack(f"<{a.games}b", read(a.games))
            for k, (g, t) in enumerate(zip(games, turns)):
                if g.is_episode_finished():
                    out.write(struct.pack("<fB", 0.0, 4) + blank)
                    continue
                before = g.get_game_variable(health)
                reward = act(g, acts(t), k == 0)
                done = g.is_episode_finished()
                flags = 0
                if not done and g.get_game_variable(health) > before:
                    flags |= 1
                if g.is_player_dead():
                    flags |= 2
                if done:
                    flags |= 4
                eye = image(g)
                if rec and k == 0:
                    rec.decided(eye)
                out.write(struct.pack("<fB", reward, flags) + eye)
        elif op == b"Q":
            break
        else:
            sys.exit(f"worker: unknown command {op!r}")
        out.flush()
    if rec:
        rec.close()
    for g in games:
        g.close()


if __name__ == "__main__":
    main()
