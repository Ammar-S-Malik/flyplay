"""A scripted driver for SuperTuxKart: pure pursuit on the track's centre line.

FlyPlay's teacher for imitation learning. SuperTuxKart's own AI drives well, but it can only label
the states it drives into itself: for a kart the player controls, `Race.get_kart_action` returns
the player's own action (checked 2026-12-11). This driver labels any state, including the ones the
fly drives into, which DAgger needs. It knows the track's geometry, which the fly never sees: its
actions are training labels only.

Steering aims at a point on the centre line a speed-dependent distance ahead. Speed: full throttle,
braking when the centre line ahead bends more sharply than the current speed allows.
"""

from __future__ import annotations

import math

import numpy as np


class CentreLine:
    """The track's centre line as a closed polyline in the ground plane (x, z), by distance."""

    def __init__(self, track) -> None:
        nodes = np.asarray(track.path_nodes, dtype=np.float64)  # (n, 2, 3): segment start and end
        dist = np.asarray(track.path_distance, dtype=np.float64)  # (n, 2)
        self.length = float(track.length)
        self.pts = nodes[:, 0, [0, 2]]
        self.d = dist[:, 0]
        self.width = np.asarray(track.path_width, dtype=np.float64).reshape(-1)
        order = np.argsort(self.d)
        self.pts, self.d, self.width = self.pts[order], self.d[order], self.width[order]

    def at(self, s: float) -> np.ndarray:
        """Point on the centre line at distance `s` (wrapped)."""
        s %= self.length
        i = int(np.searchsorted(self.d, s, side="right") - 1)
        j = (i + 1) % len(self.d)
        d0, d1 = self.d[i], self.d[j] if j else self.length
        f = 0.0 if d1 <= d0 else (s - d0) / (d1 - d0)
        return self.pts[i] + f * (self.pts[j] - self.pts[i])

    def heading(self, s: float, ds: float = 3.0) -> np.ndarray:
        v = self.at(s + ds) - self.at(s - ds)
        return v / (np.linalg.norm(v) + 1e-9)


def signed_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle from a to b in the ground plane, radians; positive is to the kart's right."""
    return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])


class Expert:
    def __init__(self, track, lookahead: float = 8.0, per_speed: float = 0.6, gain: float = 1.0,
                 bend_window: float = 30.0, corner_speed: float = 14.0, smooth: float = 0.0) -> None:
        self.line = CentreLine(track)
        self.lookahead, self.per_speed, self.gain = lookahead, per_speed, gain
        self.bend_window, self.corner_speed = bend_window, corner_speed
        # Share of the previous steering kept each decision (0: none). Smoother labels are easier to imitate.
        self.smooth, self.last = smooth, 0.0

    def act(self, kart) -> tuple[float, float, bool]:
        """(steer −1..1, acceleration 0..1, brake) for this kart now."""
        loc = np.asarray(kart.location, dtype=np.float64)[[0, 2]]
        front = np.asarray(kart.front, dtype=np.float64)[[0, 2]]
        heading = front - loc
        heading /= np.linalg.norm(heading) + 1e-9
        s = float(kart.distance_down_track)
        speed = float(kart.speed)
        target = self.line.at(s + self.lookahead + self.per_speed * speed)
        angle = signed_angle(heading, target - loc)
        steer = float(np.clip(SIGN * self.gain * angle / max(float(kart.max_steer_angle), 1e-3), -1.0, 1.0))
        steer = self.smooth * self.last + (1.0 - self.smooth) * steer
        self.last = steer
        # How much the road turns over the next stretch: brake if that is too fast for it.
        bend = abs(signed_angle(self.line.heading(s + 5.0), self.line.heading(s + 5.0 + self.bend_window)))
        limit = self.corner_speed + (40.0 - self.corner_speed) * max(0.0, 1.0 - bend / 1.2)
        brake = speed > limit + 2.0
        accel = 0.0 if brake else 1.0
        return steer, accel, brake


# SuperTuxKart's steer sign relative to `signed_angle`; set from a test drive (see __main__).
SIGN = -1.0


if __name__ == "__main__":
    import argparse
    import sys
    import os

    sys.path.insert(0, os.path.dirname(__file__))
    import game

    p = argparse.ArgumentParser()
    p.add_argument("--tracks", default="lighthouse,zengarden,hacienda,cornfield_crossing,snowmountain")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--sign", type=float, default=SIGN)
    p.add_argument("--ai", action="store_true", help="drive with SuperTuxKart's AI instead, for comparison")
    a = p.parse_args()
    SIGN = a.sign
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    pystk2.init(pystk2.GraphicsConfig.ld())
    for name in a.tracks.split(","):
        rc = pystk2.RaceConfig(track=name, num_kart=1, laps=99, seed=1)
        rc.step_size = 0.1
        rc.players[0].controller = (pystk2.PlayerConfig.Controller.AI_CONTROL if a.ai
                                    else pystk2.PlayerConfig.Controller.PLAYER_CONTROL)
        race = pystk2.Race(rc)
        race.start()
        world, track = pystk2.WorldState(), pystk2.Track()
        track.update()
        world.update()
        while world.time <= 0:
            race.step() if a.ai else race.step(pystk2.Action())
            world.update()
        ex = Expert(track)
        off, steps, best = 0, int(a.seconds / 0.1), 0.0
        for _ in range(steps):
            if a.ai:
                race.step()
            else:
                st, ac, br = ex.act(world.karts[0])
                race.step(pystk2.Action(steer=st, acceleration=ac, brake=br))
            world.update()
            k = world.karts[0]
            off += not k.is_on_road
            best = max(best, float(k.overall_distance))
        k = world.karts[0]
        print(f"{name:20s} {'AI' if a.ai else 'expert'}: {best:7.0f} m in {a.seconds:.0f} s, laps {k.finished_laps}, "
              f"off road {100 * off / steps:4.1f}%, track {track.length:.0f} m", flush=True)
        race.stop()
        del race
    pystk2.clean()
