"""A SuperTuxKart game worker for FlyPlay's Rust side (crates/stk).

One race per process (pystk2 can only be initialised once per process), talking binary over
stdin/stdout, as the Doom workers do.

Start-up: the worker writes b"FLYSTK01" once the engine is ready.

Commands (little-endian):
    b"R" u64 seed     new episode: a solo race on tracks[seed % len(tracks)]; reply: 1 record
    b"S" f32 steer    one decision, full acceleration, steer -1 (left) to 1 (right); reply: 1 record
    b"Q"              quit

Record: f32 reward (metres of new progress), u8 flags (1 new progress, 2 off road,
4 episode over), then side*side grey bytes (row-major; zeros once the episode is over).

An episode starts after the start countdown (the kart can't move during it) and `--jitter`
decisions of seeded random steering, so the fly can't memorise one run. Progress is the kart's
distance along the track, counted only past the best so far, so circling or reversing earns
nothing. The episode ends after `--stall` seconds of game time without new progress.

With `--record <folder>`, the worker saves its latest episode for `python/stk/replay.py`:
run.json (track, seed, settings, and per decision the steering, kart position, progress,
speed and on-road flag; jitter decisions included) and eye.bin (the fly's side*side image
before each of its decisions).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

import game

READY = b"FLYSTK01"
PROGRESS, OFF_ROAD, OVER = 1, 2, 4


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", required=True, help="comma-separated track names")
    p.add_argument("--step", type=float, default=0.1, help="game seconds per decision")
    p.add_argument("--size", default="128x96", help="render size, WxH")
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--mirror", action="store_true", help="flip the image left to right")
    p.add_argument("--stall", type=float, default=5.0, help="game seconds without new progress that end an episode")
    p.add_argument("--jitter", type=int, default=5, help="random-steering decisions after the countdown")
    p.add_argument("--record", help="save the latest episode into this folder, for replay.py")
    a = p.parse_args()

    # The engine prints to stdout from C++; keep the real stdout for the protocol and send
    # everything else written to file descriptor 1 to stderr.
    proto = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    tracks = a.tracks.split(",")
    width, height = (int(v) for v in a.size.lower().split("x"))
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    pystk2.init(game.graphics(pystk2, width, height))
    known = set(pystk2.list_tracks())
    for t in tracks:
        if t not in known:
            sys.exit(f"worker: unknown track {t!r}; race tracks are {sorted(known)}")

    inp, out = sys.stdin.buffer, proto
    blank = bytes(a.side * a.side)
    stall_steps = max(1, round(a.stall / a.step))
    world = pystk2.WorldState()
    race = None
    length = 1.0
    best = 0.0
    since_best = 0
    over = True
    rec: dict | None = None  # the episode being recorded
    eyes: list[bytes] = []

    def save() -> None:
        if a.record and rec is not None:
            os.makedirs(a.record, exist_ok=True)
            with open(os.path.join(a.record, "run.json"), "w") as f:
                json.dump(rec, f)
            with open(os.path.join(a.record, "eye.bin"), "wb") as f:
                f.write(b"".join(eyes))

    def note(kind: str, steer: float) -> None:
        if rec is not None:
            k = world.karts[0]
            rec["decisions"].append(
                {
                    "kind": kind,
                    "steer": steer,
                    "location": [float(v) for v in k.location],
                    "progress": progress(),
                    "speed": float(k.speed),
                    "on_road": bool(k.is_on_road),
                }
            )

    def progress() -> float:
        """Metres along the track from the start line. Before the kart first crosses the line it
        reads about minus one lap; shift that so progress is continuous through the line."""
        d = float(world.karts[0].overall_distance)
        return d + length if d < -length / 2 else d

    def image() -> bytes:
        frame = np.asarray(race.render_data[0].image)
        if a.mirror:
            frame = frame[:, ::-1]
        return game.squash(frame, a.side).tobytes()

    def start(seed: int) -> None:
        nonlocal race, length, best, since_best, over, rec
        save()
        if race is not None:
            race.stop()
            race = None
        config = pystk2.RaceConfig(track=tracks[seed % len(tracks)], num_kart=1, seed=seed % 2**31, laps=99)
        config.step_size = a.step
        config.overlay = False
        config.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
        race = pystk2.Race(config)
        race.start()
        track = pystk2.Track()
        track.update()
        length = float(track.length)
        # The countdown: the kart can't move yet, and accelerating early is penalised.
        world.update()
        while world.time <= 0:
            race.step(pystk2.Action())
            world.update()
        if a.record:
            rec = {"track": config.track, "seed": seed, "race_seed": config.seed, "step": a.step,
                   "size": a.size, "side": a.side, "mirror": a.mirror, "length": length, "decisions": []}
            eyes.clear()
        rng = np.random.default_rng(seed)
        for _ in range(a.jitter):
            steer = float(rng.uniform(-1, 1))
            race.step(pystk2.Action(steer=steer, acceleration=1.0))
            world.update()
            note("jitter", steer)
        world.update()
        best, since_best, over = progress(), 0, False

    def read(n: int) -> bytes:
        b = inp.read(n)
        if len(b) != n:
            sys.exit(0)  # Rust closed the pipe
        return b

    out.write(READY)
    out.flush()
    while True:
        op = read(1)
        if op == b"R":
            (seed,) = struct.unpack("<Q", read(8))
            start(seed)
            eye = image()
            if rec is not None:
                eyes.append(eye)
            out.write(struct.pack("<fB", 0.0, 0) + eye)
        elif op == b"S":
            (steer,) = struct.unpack("<f", read(4))
            if over:
                out.write(struct.pack("<fB", 0.0, OVER) + blank)
            else:
                steer = float(np.clip(steer, -1, 1))
                race.step(pystk2.Action(steer=steer, acceleration=1.0))
                world.update()
                note("fly", steer)
                now = progress()
                reward, flags = 0.0, 0
                if now > best:
                    reward, best, since_best = now - best, now, 0
                    flags |= PROGRESS
                else:
                    since_best += 1
                if not world.karts[0].is_on_road:
                    flags |= OFF_ROAD
                if since_best >= stall_steps:
                    over = True
                    flags |= OVER
                eye = blank if over else image()
                if rec is not None and not over:
                    eyes.append(eye)
                out.write(struct.pack("<fB", reward, flags) + eye)
        elif op == b"Q":
            save()
            break
        else:
            sys.exit(f"worker: unknown command {op!r}")
        out.flush()
    if race is not None:
        race.stop()
    pystk2.clean()


if __name__ == "__main__":
    main()
