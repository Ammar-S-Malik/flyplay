"""Drive SuperTuxKart through a live flyvis optic lobe and a linear readout; log DAgger data.

Each process runs its races one after another (pystk2 allows one race per process). Physics steps
every `step / sub` seconds (0.02 s by default, flyvis's own rate); before each sub-step the game
image, grey 64 x 48, is split into a left half (mirrored) and a right half, rendered onto two
flyvis eyes and integrated one step. At each decision (every `sub` sub-steps) the eye's state is
read exactly as flyvis_eye.py reads it offline: every cell type's voltage averaged over 7 x 7
patches of each eye and over the last `sub` sub-steps, plus its change since the last decision.

Policies:
  expert   the centre-line pursuit expert (expert.py)
  readout  a readout from fv_fit.py: steering from a ridge map, brake when its brake map passes 0.5
Every decision logs the features, the expert's action for that state and what was applied, so
readout rollouts are DAgger data. Stalled for 3 s, the game's rescue puts the kart back (counted).

Runs in data/flyvis-env (CUDA PyTorch + flyvis + pystk2):
  FLYVIS_ROOT_DIR=data/flyvis data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/fv_drive.py \
      --episodes lighthouse:700000,zengarden:700001 --policy readout --readout R.npz --out DIR

Output per episode: DIR/<track>-<seed>.npz (features float16, labels, progress) and a summary line
in DIR/episodes.csv (track, seed, metres, laps, rescues, decisions).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

if "--cpu" in sys.argv:
    # Run flyvis on the CPU: each process then reserves far less memory than with CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import flyvis  # noqa: E402
from flyvis.datasets.rendering import BoxEye  # noqa: E402

import game  # noqa: E402
from expert import Expert  # noqa: E402
from flyvis_eye import pooling  # noqa: E402


class LiveEye:
    """Two flyvis eyes integrated frame by frame."""

    def __init__(self, model: str, grid: int, dt: float, sub: int, cols: str = "all"):
        self.net = flyvis.NetworkView(flyvis.results_dir / model).init_network()
        self.box = BoxEye()
        fidx, count, all_cols, motion_cols, _ = pooling(self.net, grid)
        dev = flyvis.device
        self.fidx = torch.tensor(fidx, device=dev)
        self.count = torch.tensor(np.maximum(count, 1), device=dev)
        self.cols = torch.tensor(all_cols if cols == "all" else motion_cols, device=dev)
        self.n_feat = len(count)
        self.dt, self.sub = dt, sub
        self.state = None
        self.recent = collections.deque(maxlen=sub)

    def _stim(self, grey: np.ndarray) -> torch.Tensor:
        m = torch.tensor(grey, dtype=torch.float32, device=flyvis.device) / 255.0
        half = m.shape[1] // 2
        eyes = torch.stack([m[:, :half].flip(1), m[:, half:]])  # (2, h, w/2)
        return self.box(eyes[:, None])  # (2, 1, 1, 721)

    def reset(self, grey: np.ndarray) -> None:
        with torch.no_grad():
            self.state = self.net.fade_in_state(1.0, self.dt, self._stim(grey)[:, 0])
        self.recent.clear()

    def step(self, grey: np.ndarray) -> None:
        with torch.no_grad():
            self.state = self.net.simulate(self._stim(grey), self.dt, initial_state=self.state, as_states=True)[-1]
            act = self.state.nodes.activity  # (2, cells)
            pooled = torch.zeros(2, self.n_feat, device=act.device)
            pooled.index_add_(1, self.fidx, act)
            pooled = (pooled / self.count)[:, self.cols]
            self.recent.append(pooled.reshape(-1))

    def features(self) -> np.ndarray:
        return torch.stack(list(self.recent)).mean(0).cpu().numpy()


class PixelEye:
    """The control eye: the grey frame itself, pooled 2 x 2 (32 x 24), averaged over the decision's sub-steps."""

    def __init__(self, sub: int):
        self.recent = collections.deque(maxlen=sub)

    def reset(self, grey: np.ndarray) -> None:
        self.recent.clear()

    def step(self, grey: np.ndarray) -> None:
        g = grey.astype(np.float32) / 255.0
        h, w = g.shape
        self.recent.append(g.reshape(h // 2, 2, w // 2, 2).mean((1, 3)).reshape(-1))

    def features(self) -> np.ndarray:
        return np.stack(list(self.recent)).mean(0)


class Readout:
    def __init__(self, path: str):
        r = np.load(path)
        self.mu, self.sd = r["mu"], r["sd"]
        self.w, self.b = r["w_steer"], float(r["b_steer"])
        self.wb, self.bb = r["w_brake"], float(r["b_brake"])
        self.gain = float(r["gain"]) if "gain" in r else 1.0

    def act(self, x: np.ndarray, prev: np.ndarray) -> tuple[float, float, bool]:
        z = (np.concatenate([x, x - prev]) - self.mu) / self.sd
        steer = float(np.clip(self.gain * (z @ self.w + self.b), -1, 1))
        brake = bool(z @ self.wb + self.bb > 0.5)
        return steer, (0.0 if brake else 1.0), brake


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", required=True, help="track:seed,track:seed,...")
    p.add_argument("--policy", choices=["expert", "readout"], default="readout")
    p.add_argument("--readout")
    p.add_argument("--decisions", type=int, default=600)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--sub", type=int, default=5)
    p.add_argument("--size", default="128x96")
    p.add_argument("--fast-view", default="grey64x48")
    p.add_argument("--model", default="flow/0000/000")
    p.add_argument("--eye", choices=["flyvis", "pixels"], default="flyvis",
                   help="pixels: the control, a readout on the grey frame itself")
    p.add_argument("--grid", type=int, default=7)
    p.add_argument("--cols", default="all", choices=["all", "motion"])
    p.add_argument("--noise", type=float, default=0.0, help="steering noise sd on the applied action")
    p.add_argument("--no-features", action="store_true", help="don't save features (scoring only)")
    p.add_argument("--blind", action="store_true", help="feed the eyes a constant grey frame")
    p.add_argument("--record", help="also write run.json for replay.py here, one subfolder per episode")
    p.add_argument("--gpu-share", type=float, default=0.12)
    p.add_argument("--cpu", action="store_true", help="run flyvis on the CPU (one thread)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.eye == "flyvis" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    else:
        torch.set_num_threads(1)

    sys.stdout = sys.stderr
    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    w, h = (int(v) for v in a.size.lower().split("x"))
    pystk2.init(game.graphics(pystk2, w, h))
    eye = LiveEye(a.model, a.grid, a.step / a.sub, a.sub, a.cols) if a.eye == "flyvis" else PixelEye(a.sub)
    pol = Readout(a.readout) if a.policy == "readout" else None
    world = pystk2.WorldState()

    for spec in a.episodes.split(","):
        name, seed = spec.split(":")
        seed = int(seed)
        rng = np.random.default_rng(seed)
        t0 = time.time()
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

        def grey():
            g = game.view(np.asarray(race.render_data[0].image), a.fast_view)
            g = g.reshape(int(a.fast_view.split("x")[1]), -1)
            return np.full_like(g, 128) if a.blind else g

        eye.reset(grey())
        n = a.decisions
        if a.eye == "flyvis":
            dim = 2 * len(eye.cols)
        else:
            fw, fh = (int(v) for v in a.fast_view.removeprefix("grey").split("x"))
            dim = (fw // 2) * (fh // 2)
        feats = np.zeros((n, 0 if a.no_features else dim), dtype=np.float16)
        cols = {k: np.zeros(n, dtype=np.float32) for k in
                ["steer", "accel", "brake", "applied", "applied_brake", "speed", "progress", "stuck"]}
        length, offset, last = float(track.length), 0.0, None
        prev = None
        rescues = 0
        last_rescue = -10**9
        rec = {"track": name, "seed": seed, "step": a.step, "sub": a.sub, "size": a.size, "length": length,
               "policy": a.policy, "readout": a.readout, "blind": a.blind, "fast_view": a.fast_view,
               "decisions": []} if a.record else None
        frames = []
        for t in range(n):
            kart = world.karts[0]
            g0 = grey()
            eye.step(g0)
            if rec is not None:
                frames.append(g0.astype(np.uint8))
            x = eye.features()
            if prev is None:
                prev = x
            steer, accel, brake = ex.act(kart)
            raw = float(kart.overall_distance)
            if last is None:
                offset = length if raw < -length / 2 else 0.0
            elif raw - last > length / 2:
                offset -= length
            elif raw - last < -length / 2:
                offset += length
            last = raw
            if not a.no_features:
                feats[t] = x
            cols["steer"][t], cols["accel"][t], cols["brake"][t] = steer, accel, brake
            cols["speed"][t], cols["progress"][t] = float(kart.speed), raw + offset
            # Stalled: under 3 m of progress over the last 3 s, not counting the 3 s after a rescue (the
            # rescue moves the kart and its animation holds it still, so those seconds mean nothing).
            since = max(t - 30, last_rescue + 30, 0)
            stalled = t - since >= 30 and cols["progress"][t] - cols["progress"][since] < 3.0
            cols["stuck"][t] = float(stalled)
            # Rescue when stalled, and again every 3 s while still stalled (a kart pinned against a
            # wall stays stalled; before 2026-12-11 it was rescued only once).
            if stalled and t - last_rescue >= 30:
                rescues += 1
                last_rescue = t
                act = pystk2.Action(rescue=True)
                cols["applied"][t] = 0.0
            else:
                if pol is not None:
                    steer, accel, brake = pol.act(x, prev)
                if a.noise > 0:
                    steer = float(np.clip(steer + rng.normal(0, a.noise), -1, 1))
                cols["applied"][t], cols["applied_brake"][t] = steer, float(brake)
                act = pystk2.Action(steer=steer, acceleration=accel, brake=brake)
            if rec is not None:
                loc = [float(v) for v in kart.location]
                rec["decisions"].append({"steer": float(cols["applied"][t]), "accel": float(act.acceleration),
                                         "brake": bool(act.brake), "rescue": bool(act.rescue),
                                         "progress": float(cols["progress"][t]), "speed": float(kart.speed),
                                         "location": loc})
            prev = x
            race.step(act)
            world.update()
            for _ in range(a.sub - 1):
                eye.step(grey())
                race.step(act)
                world.update()
        metres = float(cols["progress"][-1])
        laps = int(metres // length) if length > 0 else 0
        race.stop()
        del race
        if not a.no_features:
            np.savez(os.path.join(a.out, f"{name}-{seed}.npz"), feats=feats, track=name, seed=seed, **cols)
        if rec is not None:
            d = os.path.join(a.record, f"{name}-{seed}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "run.json"), "w") as f:
                json.dump(rec, f)
            np.stack(frames).tofile(os.path.join(d, "eye.bin"))
        with open(os.path.join(a.out, "episodes.csv"), "a") as f:
            f.write(f"{name},{seed},{metres:.1f},{laps},{rescues},{n}\n")
        print(f"{name} seed {seed}: {metres:.0f} m, laps {laps} (lap {length:.0f} m), rescues {rescues}, "
              f"{time.time() - t0:.0f} s", flush=True)
    pystk2.clean()


if __name__ == "__main__":
    main()
