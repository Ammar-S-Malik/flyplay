"""SuperTuxKart races in worker processes, stepped in lock-step for one batched brain.

Each worker owns one pystk2 instance (pystk2 runs one race per process) and runs races back to back:
when one ends it starts the next and returns that race's first frame. Workers import neither torch
nor CUDA, so each costs only SuperTuxKart's own memory (about 1 GB committed).

Per decision (--step s of game time) a worker returns the grey view (h x w, 0..1), the reward and
whether the race ended. Reward (the plan's section 3.2, adapted):
    + metres of progress along the track's centre line since the last decision (laps included)
    - `rescue_penalty` when the kart is stuck and gets rescued (no progress over 3 s)
    - `offroad_penalty` x metres beyond the road's edge, the edge taken as half the track's width
      either side of its centre line (SuperTuxKart's own on-road flag proved unreliable: the expert
      reads off road 30% of the time)
Progress already pays for speed and laps. A race ends after `decisions`
decisions or `laps` laps.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys

import numpy as np

STK = os.path.join(os.path.dirname(__file__), "..", "..", "legacy", "stk-flyvis", "python", "stk")

# The plan's discrete action set (section 2.2) without items: (steer, acceleration, brake, drift).
ACTIONS = [
    (0.0, 1.0, False, False),   # accelerate
    (-0.5, 1.0, False, False),  # accelerate + half left
    (0.5, 1.0, False, False),   # accelerate + half right
    (-1.0, 1.0, False, False),  # accelerate + left
    (1.0, 1.0, False, False),   # accelerate + right
    (-1.0, 1.0, False, True),   # accelerate + drift left
    (1.0, 1.0, False, True),    # accelerate + drift right
    (0.0, 0.0, True, False),    # brake / reverse
]
ACTION_NAMES = ["accel", "half_left", "half_right", "left", "right", "drift_left", "drift_right", "brake"]


def _offroad(line, kart) -> float:
    """Metres beyond the road edge (0 on the road): distance to the centre line minus half its width."""
    s = float(kart.distance_down_track)
    loc = np.asarray(kart.location, dtype=np.float64)[[0, 2]]
    c, hdg = line.at(s), line.heading(s)
    lateral = abs(hdg[0] * (loc - c)[1] - hdg[1] * (loc - c)[0])
    i = int(np.searchsorted(line.d, s % line.length, side="right") - 1)
    return max(0.0, lateral - float(line.width[i]) / 2)


def _worker(conn, size: str, view: str, step: float, rescue_penalty: float, offroad_penalty: float = 0.0) -> None:
    sys.path.insert(0, STK)
    sys.stdout = open(os.devnull, "w")
    import game
    from expert import Expert

    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    w, h = (int(v) for v in size.split("x"))
    pystk2.init(game.graphics(pystk2, w, h))
    vw, vh = (int(v) for v in view.split("x"))
    spec = f"grey{vw}x{vh}"
    world = pystk2.WorldState()
    per_s = round(1 / step)
    race = None
    st = {}

    def frame():
        return game.view(np.asarray(race.render_data[0].image), spec).reshape(vh, vw).astype(np.float32) / 255.0

    def start(track, seed, decisions, laps):
        nonlocal race
        if race is not None:
            race.stop()
            del race
        rc = pystk2.RaceConfig(track=track, num_kart=1, seed=seed % 2**31, laps=99)
        rc.step_size = step
        rc.overlay = False
        rc.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
        race = pystk2.Race(rc)
        race.start()
        tr = pystk2.Track()
        tr.update()
        world.update()
        while world.time <= 0:
            race.step(pystk2.Action())
            world.update()
        st.update(track=track, seed=seed, decisions=decisions, laps=laps, length=float(tr.length), expert=Expert(tr),
                  t=0, last=None, offset=0.0, progress=0.0, hist=[], rescues=0, last_rescue=-10**9, ret=0.0, offroad=0)
        st["progress"] = progress_now()
        st["hist"] = [st["progress"]]
        return frame()

    def progress_now():
        raw = float(world.karts[0].overall_distance)
        L = st["length"]
        if st["last"] is None:
            st["offset"] = L if raw < -L / 2 else 0.0
        elif raw - st["last"] > L / 2:
            st["offset"] -= L
        elif raw - st["last"] < -L / 2:
            st["offset"] += L
        st["last"] = raw
        return raw + st["offset"]

    while True:
        cmd, arg = conn.recv()
        if cmd == "close":
            if race is not None:
                race.stop()
            pystk2.clean()
            conn.close()
            return
        if cmd == "start":
            conn.send(start(*arg))
            continue
        # cmd == "step": arg is an action index
        t = st["t"]
        kart = world.karts[0]
        hist = st["hist"]
        since = max(t - 3 * per_s, st["last_rescue"] + 3 * per_s, 0)
        stalled = t - since >= 3 * per_s and hist[t] - hist[since] < 3.0
        ex_steer = float(st["expert"].act(kart)[0])
        reward = 0.0
        if stalled and t - st["last_rescue"] >= 3 * per_s:
            st["rescues"] += 1
            st["last_rescue"] = t
            reward -= rescue_penalty
            act = pystk2.Action(rescue=True)
        else:
            s, a, b, d = ACTIONS[arg]
            act = pystk2.Action(steer=s, acceleration=a, brake=b, drift=d)
        race.step(act)
        world.update()
        p = progress_now()
        # A rescue can move the kart along the track: don't pay (or charge) for that jump.
        reward += 0.0 if act.rescue else float(np.clip(p - st["progress"], -10, 10))
        st["progress"] = p
        off = _offroad(st["expert"].line, world.karts[0])
        reward -= offroad_penalty * off
        st["offroad"] += off > 0
        hist.append(p)
        st["t"] = t + 1
        st["ret"] += reward
        laps = p / st["length"]
        done = st["t"] >= st["decisions"] or laps >= st["laps"]
        info = {"speed": float(kart.speed), "expert_steer": ex_steer, "rescued": bool(act.rescue)}
        if done:
            info["episode"] = {"track": st["track"], "seed": st["seed"], "metres": p, "laps": laps,
                               "decisions": st["t"], "rescues": st["rescues"], "return": st["ret"],
                               "offroad": st["offroad"] / st["t"],
                               "finished": laps >= st["laps"]}
        conn.send((frame(), reward, done, info))


class Races:
    """N workers. `start(i, track, seed)` begins a race in worker i; `step(actions)` steps them all."""

    def __init__(self, n: int, size: str = "128x96", view: str = "32x24", step: float = 0.1,
                 decisions: int = 600, laps: float = 3.0, rescue_penalty: float = 10.0, offroad_penalty: float = 0.0):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=_worker, args=(b, size, view, step, rescue_penalty, offroad_penalty), daemon=True)
            pr.start()
            self.conns.append(a)
            self.procs.append(pr)
        self.n, self.decisions, self.laps = n, decisions, laps

    def start(self, i: int, track: str, seed: int) -> np.ndarray:
        self.conns[i].send(("start", (track, seed, self.decisions, self.laps)))
        return self.conns[i].recv()

    def start_all(self, specs) -> np.ndarray:
        for c, (track, seed) in zip(self.conns, specs):
            c.send(("start", (track, seed, self.decisions, self.laps)))
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", int(a)))
        out = [c.recv() for c in self.conns]
        frames, rewards, dones, infos = zip(*out)
        return np.stack(frames), np.array(rewards, np.float32), np.array(dones), list(infos)

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
