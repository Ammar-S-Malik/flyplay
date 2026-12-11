"""Record labelled SuperTuxKart driving for imitation learning (plan milestone 5).

The scripted expert (expert.py) drives, with noise so the recording includes the kart off line and
recovering: Gaussian noise on its steering (a different size per episode) and occasional swerves of
random steering. Every decision is labelled with the expert's clean action for that state, whatever
was actually applied. Episodes have a fixed number of decisions so a brain batch can run them in
lockstep.

Output folder:
  frames.bin  FLYREC01, u32 episodes, u32 decisions per episode, u32 side, then episodes x decisions
              frames of side*side grey bytes, in order (the image the fly would see before acting;
              with --cue B, the last 2B bytes are the look-ahead cue, as in worker.py)
  fast.bin    only with --sub N > 1: FLYFAST1, u32 episodes, decisions, sub, height, width, then
              episodes x decisions x sub grey frames (--fast-view), one before each physics sub-step
              of step/sub seconds; the first of each decision is the decision's own moment
  labels.npz  per frame: episode, t, track, expert steer/accel/brake, applied steer, speed, on_road,
              progress (m), bend ahead (rad)

  data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/record.py --tracks lighthouse --episodes 8 --first-seed 0 --out results/rec/lighthouse-0
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import game  # noqa: E402
from expert import Expert, signed_angle  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", required=True)
    p.add_argument("--episodes", type=int, default=8, help="per track")
    p.add_argument("--decisions", type=int, default=300)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--size", default="128x96")
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--view", default="", help="column-view frame, rgbWxH or greyWxH, filling side*side bytes")
    p.add_argument("--cue", type=int, default=0, help="look-ahead cue bins per bearing (0: none), in the frame's tail")
    p.add_argument("--sub", type=int, default=1, help="physics sub-steps per decision, each filmed into fast.bin")
    p.add_argument("--fast-view", default="grey64x48", help="greyWxH frame for fast.bin")
    p.add_argument("--noise", default="0,0.15,0.3", help="steering noise sd, cycled over episodes")
    p.add_argument("--swerve", type=float, default=0.01, help="chance per decision of starting a swerve")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    noises = [float(v) for v in a.noise.split(",")]

    sys.stdout = sys.stderr
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    w, h = (int(v) for v in a.size.lower().split("x"))
    pystk2.init(game.graphics(pystk2, w, h))

    tracks = a.tracks.split(",")
    n_ep = a.episodes * len(tracks)
    frames = np.zeros((n_ep, a.decisions, a.side * a.side), dtype=np.uint8)
    cols = {k: np.zeros((n_ep, a.decisions), dtype=np.float32) for k in
            ["steer", "accel", "brake", "applied", "speed", "on_road", "progress", "bend", "stuck"]}
    fw, fh = (int(v) for v in a.fast_view.removeprefix("grey").split("x"))
    fast = np.zeros((n_ep, a.decisions, a.sub, fh * fw), dtype=np.uint8) if a.sub > 1 else None
    track_of = []
    world = pystk2.WorldState()
    ep = 0
    for name in tracks:
        for k in range(a.episodes):
            seed = a.first_seed + k
            rng = np.random.default_rng(hash((name, seed)) % 2**32)
            rc = pystk2.RaceConfig(track=name, num_kart=1, seed=seed % 2**31, laps=99)
            rc.step_size = a.step / a.sub
            rc.overlay = False
            rc.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
            race = pystk2.Race(rc)
            race.start()
            track = pystk2.Track()
            track.update()
            ex = Expert(track)
            world.update()
            while world.time <= 0:
                race.step(pystk2.Action())
                world.update()
            sd = noises[k % len(noises)]
            swerve_left, swerve_steer = 0, 0.0
            length, offset, last = float(track.length), 0.0, None
            for t in range(a.decisions):
                kart = world.karts[0]
                cue = game.cue_code(game.cue_bearings(kart, ex), a.cue) if a.cue else None
                frames[ep, t] = game.eye(np.asarray(race.render_data[0].image), a.side, a.view, cue)
                steer, accel, brake = ex.act(kart)
                # As the worker: before the first crossing the engine reads about minus one lap,
                # and a jump of more than half a lap is a wrap.
                raw = float(kart.overall_distance)
                if last is None:
                    offset = length if raw < -length / 2 else 0.0
                elif raw - last > length / 2:
                    offset -= length
                elif raw - last < -length / 2:
                    offset += length
                last = raw
                s = float(kart.distance_down_track)
                cols["steer"][ep, t], cols["accel"][ep, t], cols["brake"][ep, t] = steer, accel, brake
                cols["speed"][ep, t], cols["on_road"][ep, t] = float(kart.speed), float(kart.is_on_road)
                cols["progress"][ep, t] = raw + offset
                cols["bend"][ep, t] = signed_angle(ex.line.heading(s + 5.0), ex.line.heading(s + 35.0))
                # Stalled for 3 s (a wall, deep off road): the game's rescue puts the kart back on
                # the road. Those frames are flagged so training can leave them out.
                stalled = t >= 30 and cols["progress"][ep, t] - cols["progress"][ep, t - 30] < 3.0
                cols["stuck"][ep, t] = float(stalled)
                if stalled and cols["stuck"][ep, max(0, t - 30):t].sum() == 0:
                    if fast is not None:
                        fast[ep, t, :] = game.view(np.asarray(race.render_data[0].image), a.fast_view).ravel()
                    race.step(pystk2.Action(rescue=True))
                    world.update()
                    cols["applied"][ep, t] = steer
                    continue
                if swerve_left == 0 and rng.random() < a.swerve:
                    swerve_left, swerve_steer = int(rng.integers(3, 9)), float(rng.uniform(-1, 1))
                if swerve_left > 0:
                    applied, swerve_left = swerve_steer, swerve_left - 1
                    accel, brake = 1.0, False
                else:
                    applied = float(np.clip(steer + rng.normal(0, sd), -1, 1)) if sd > 0 else steer
                cols["applied"][ep, t] = applied
                act = pystk2.Action(steer=applied, acceleration=accel, brake=brake)
                for j in range(a.sub):
                    if fast is not None:
                        fast[ep, t, j] = game.view(np.asarray(race.render_data[0].image), a.fast_view).ravel()
                    race.step(act)
                    world.update()
            print(f"{name} seed {seed} noise {sd}: {cols['progress'][ep, -1]:.0f} m, "
                  f"on road {100 * cols['on_road'][ep].mean():.0f}%, stuck {100 * cols['stuck'][ep].mean():.0f}%", flush=True)
            track_of.append(name)
            race.stop()
            del race
            ep += 1
    pystk2.clean()

    with open(os.path.join(a.out, "frames.bin"), "wb") as f:
        f.write(b"FLYREC01" + struct.pack("<III", n_ep, a.decisions, a.side))
        f.write(frames.tobytes())
    if fast is not None:
        with open(os.path.join(a.out, "fast.bin"), "wb") as f:
            f.write(b"FLYFAST1" + struct.pack("<IIIII", n_ep, a.decisions, a.sub, fh, fw))
            f.write(fast.tobytes())
    np.savez(os.path.join(a.out, "labels.npz"), track=np.array(track_of), **cols)


if __name__ == "__main__":
    main()
