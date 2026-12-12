"""Phase 1, closed loop: let the untrained FlyWire brain steer a kart in SuperTuxKart through DNa02.

No training. Every decision (--step s of game time) the frame is mapped onto the eyes (eyes.py), the
brain runs --window-ms of biological time (the plan's 10 to 20 ms per game frame), and the steering is
    steer = clip(gain * sign * s, -1, 1),  s = (R - L) / (R + L)
over DNa02's spike counts, smoothed over decisions (an exponential average keeping --smooth of the last).
sign +1 reads DNa02 as biology does (it fires before ipsilateral turns: right DNa02, right turn);
sign -1 is the opposite reading, run as a check. Full throttle throughout. Stalled for 3 s, the game's
rescue puts the kart back, as in legacy/stk-flyvis.

Policies: brain (the above), straight (steer 0), expert (legacy/stk-flyvis's centre-line driver, the
ceiling). --wiring shuffle<k> swaps in the control connectome. Under any policy the brain also runs,
so every decision logs DNa02's index next to the expert's steering label for that state: whether the
reflex points the way a good driver would turn.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/reflex_drive.py --episodes lighthouse:900001 \
      --policy brain --sign 1 --out results/phase1/drive/flywire+

Output: one npz per episode (per-decision log) and a line per episode in OUT/episodes.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "legacy", "stk-flyvis", "python", "stk"))
import connectome  # noqa: E402
import game  # noqa: E402
import lif  # noqa: E402
from expert import Expert  # noqa: E402
from eyes import Eyes, to_view  # noqa: E402
from readout import Readout  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", required=True, help="track:seed,track:seed,...")
    p.add_argument("--policy", choices=["brain", "straight", "expert"], default="brain")
    p.add_argument("--wiring", default="flywire", help="flywire or shuffle<k>")
    p.add_argument("--inputs", default="photoreceptors")
    p.add_argument("--sign", type=float, default=1.0)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--smooth", type=float, default=0.5)
    p.add_argument("--window-ms", type=float, default=20.0)
    p.add_argument("--decisions", type=int, default=600)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--size", default="128x96")
    p.add_argument("--view", default="32x24")
    p.add_argument("--max-rate", type=float, default=150.0)
    p.add_argument("--blind", action="store_true", help="show the eyes a constant grey frame")
    p.add_argument("--record", help="write run.json and the eye frames per episode here")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gpu-share", type=float, default=0.2)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    dev = "cuda"
    sys.stdout = sys.stderr

    real = connectome.load()
    conn = real if a.wiring == "flywire" else real.shuffled(1000 + int(a.wiring.removeprefix("shuffle")))
    prm = lif.Params()
    brain = lif.Brain(conn.matrix(prm.w_syn, dev), 1, prm)
    view = tuple(int(v) for v in a.view.split("x"))
    eyes = Eyes(real, a.inputs, view, a.max_rate, device=dev)
    ro = Readout(real)
    names = ro.names
    il, ir = names.index("DNa02_L"), names.index("DNa02_R")
    steps = round(a.window_ms / prm.dt)
    dn_idx = torch.tensor(np.concatenate(ro.idx), device=dev)
    dn_group = torch.tensor(np.concatenate([[k] * len(ix) for k, ix in enumerate(ro.idx)]), device=dev)
    dn_size = np.array([len(ix) for ix in ro.idx], np.float32)
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    pystk2 = game.load()
    pystk2.set_log_level(pystk2.LogLevel.error)
    w, h = (int(v) for v in a.size.lower().split("x"))
    pystk2.init(game.graphics(pystk2, w, h))
    world = pystk2.WorldState()

    for spec in a.episodes.split(","):
        name, seed = spec.split(":")
        seed = int(seed)
        t0 = time.time()
        rc = pystk2.RaceConfig(track=name, num_kart=1, seed=seed % 2**31, laps=99)
        rc.step_size = a.step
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
        brain.reset()
        eyes.reset()
        n = a.decisions
        log = {k: np.zeros(n, np.float32) for k in
               ["index", "expert_steer", "applied", "speed", "progress", "on_road", "stuck"]}
        dn = np.zeros((n, len(names)), np.float32)
        length, offset, last, ema = float(track.length), 0.0, None, None
        rescues, last_rescue = 0, -10**9
        rec = {"track": name, "seed": seed, "step": a.step, "sub": 1, "size": a.size, "length": length,
               "policy": a.policy, "wiring": a.wiring, "sign": a.sign, "decisions": []} if a.record else None
        frames = []
        for t in range(n):
            kart = world.karts[0]
            img = to_view(np.asarray(race.render_data[0].image), view)
            if a.blind:
                img = np.full_like(img, 0.5)
            if rec is not None:
                frames.append(np.rint(img * 255).astype(np.uint8))
            counts = brain.run(eyes.rates(torch.tensor(img[None], dtype=torch.float32, device=dev)), steps, gen)
            c = torch.zeros(len(names), device=dev).index_add_(0, dn_group, counts[dn_idx, 0]).cpu().numpy()
            dn[t] = c * 1000.0 / a.window_ms / dn_size
            ema = c if ema is None else a.smooth * ema + (1 - a.smooth) * c
            tot = ema[il] + ema[ir]
            index = float((ema[ir] - ema[il]) / tot) if tot > 0 else 0.0
            ex_steer, _, _ = ex.act(kart)
            raw = float(kart.overall_distance)
            if last is None:
                offset = length if raw < -length / 2 else 0.0
            elif raw - last > length / 2:
                offset -= length
            elif raw - last < -length / 2:
                offset += length
            last = raw
            log["index"][t], log["expert_steer"][t] = index, ex_steer
            log["speed"][t], log["progress"][t] = float(kart.speed), raw + offset
            log["on_road"][t] = float(getattr(kart, "is_on_road", True))
            per_s = round(1 / a.step)
            since = max(t - 3 * per_s, last_rescue + 3 * per_s, 0)
            stalled = t - since >= 3 * per_s and log["progress"][t] - log["progress"][since] < 3.0
            log["stuck"][t] = float(stalled)
            if stalled and t - last_rescue >= 3 * per_s:
                rescues += 1
                last_rescue = t
                act = pystk2.Action(rescue=True)
            else:
                if a.policy == "brain":
                    steer = float(np.clip(a.gain * a.sign * index, -1, 1))
                elif a.policy == "expert":
                    steer = ex_steer
                else:
                    steer = 0.0
                log["applied"][t] = steer
                act = pystk2.Action(steer=steer, acceleration=1.0)
            if rec is not None:
                rec["decisions"].append({"steer": float(log["applied"][t]), "accel": float(act.acceleration),
                                         "brake": False, "rescue": bool(act.rescue),
                                         "progress": float(log["progress"][t]), "speed": float(kart.speed),
                                         "location": [float(v) for v in kart.location]})
            race.step(act)
            world.update()
        metres = float(log["progress"][-1])
        race.stop()
        del race
        live = log["stuck"] == 0
        corr = float(np.corrcoef(log["index"][live], log["expert_steer"][live])[0, 1]) if log["index"][live].std() > 0 else 0.0
        np.savez(os.path.join(a.out, f"{name}-{seed}.npz"), dn=dn, dn_names=np.array(names), **log)
        if rec is not None:
            d = os.path.join(a.record, f"{name}-{seed}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "run.json"), "w") as f:
                json.dump(rec, f)
            np.stack(frames).tofile(os.path.join(d, "eye.bin"))
        on_road = float(log["on_road"].mean())
        with open(os.path.join(a.out, "episodes.csv"), "a") as f:
            f.write(f"{name},{seed},{a.policy},{a.wiring},{a.sign},{metres:.1f},{rescues},{corr:.3f},{on_road:.3f},{n}\n")
        print(f"{name} seed {seed} {a.policy} {a.wiring} sign {a.sign:+g}: {metres:.0f} m (lap {length:.0f} m), "
              f"rescues {rescues}, corr(index, expert) {corr:+.2f}, on road {on_road:.0%}, {time.time() - t0:.0f} s", flush=True)
    pystk2.clean()


if __name__ == "__main__":
    main()
