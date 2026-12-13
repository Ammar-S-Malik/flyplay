"""Record the whole brain while the centre-line expert drives, for linear probes (probe_fit.py).

Races run as in ppo.py (same eyes, input rate and 20 ms brain window per 0.1 s decision). The kart is driven by
the expert snapped to the nearest of the 8 actions, except that with probability --explore per decision a random
action is held for 2 to 10 decisions, so the probes see the kart off the centre line too. Per decision it saves
every neuron's rate pooled by (type, side) (about 17,400 groups), the spike count of every single neuron
outside the optic lobe and the sensory neurons (about 44,000, as uint8), the pooled view and its change (the pixel
features), and the expert's steering for that state.

    python python/flybrain/probes/probe_record.py --wiring flywire --out results/probe/flywire
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from eyes import Eyes  # noqa: E402
from stkenv import ACTIONS, Races  # noqa: E402


def groups(cells):
    key = cells["type"].fillna("untyped").astype(str) + "_" + cells["side"].fillna("na").astype(str)
    names = sorted(key.unique())
    gid = key.map({k: i for i, k in enumerate(names)}).to_numpy()
    sc = cells.assign(key=key).groupby("key")["super_class"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "na")
    return names, gid, sc.reindex(names).to_numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wiring", default="flywire", help="flywire or shuffle<k>")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--track", default="lighthouse")
    p.add_argument("--races", type=int, default=4)
    p.add_argument("--decisions", type=int, default=600)
    p.add_argument("--episodes", type=int, default=3, help="races per worker")
    p.add_argument("--explore", type=float, default=0.05)
    p.add_argument("--inputs", default="t4t5")
    p.add_argument("--max-rate", type=float, default=20.0)
    p.add_argument("--view", default="32x24")
    p.add_argument("--window-ms", type=float, default=20.0)
    p.add_argument("--duty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=5)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.3)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    real = connectome.load()
    conn = real if a.wiring == "flywire" else real.shuffled(1000 + int(a.wiring.removeprefix("shuffle")))
    prm = lif.Params()
    n = a.races
    brain = lif.Brain(conn.matrix(prm.w_syn * a.gain, dev), n, prm)
    vw, vh = (int(v) for v in a.view.split("x"))
    eyes = Eyes(real, a.inputs, (vw, vh), a.max_rate, device=dev)
    names, gid, sc = groups(real.cells)
    single = np.flatnonzero(~real.cells["super_class"].isin(["optic", "sensory"]).to_numpy())
    single_t = torch.tensor(single, device=dev)
    gid_t = torch.tensor(gid, device=dev)
    size = torch.bincount(gid_t).float()
    steps = round(a.window_ms / prm.dt)
    ms = steps * prm.dt

    steers = np.array([s if not b and not d else 9.0 for s, _, b, d in ACTIONS])
    races = Races(n, view=a.view, decisions=a.decisions, laps=99)
    G, S, P, Y, R, T = [], [], [], [], [], []
    t0 = time.time()
    for ep in range(a.episodes):
        seeds = [a.seed * 10000 + ep * 100 + i for i in range(n)]
        frames = races.start_all([(a.track, s) for s in seeds])
        brain.reset()
        eyes.reset()
        act = np.zeros(n, int)
        hold = np.zeros(n, int)
        prev = None
        for t in range(a.decisions):
            ts = time.time()
            img = torch.tensor(frames, dtype=torch.float32, device=dev)
            counts = brain.run(eyes.rates(img), steps)
            g = torch.zeros(len(names), n, device=dev).index_add_(0, gid_t, counts) / size[:, None] * (1000 / ms)
            pooled = torch.nn.functional.avg_pool2d(img, 2).flatten(1)
            change = (pooled - prev).abs() if prev is not None else torch.zeros_like(pooled)
            prev = pooled
            frames, _, d, infos = races.step(act)
            ex = np.array([i["expert_steer"] for i in infos])
            G.append(g.T.half().cpu().numpy())
            S.append(counts[single_t].T.clamp(max=255).to(torch.uint8).cpu().numpy())
            P.append(torch.cat([pooled, change], 1).half().cpu().numpy())
            Y.append(ex)
            R.append(np.array(seeds))
            T.append(np.full(n, t))
            # Next action: the expert's (snapped), or a held random one.
            for i in range(n):
                if hold[i] > 0:
                    hold[i] -= 1
                elif rng.random() < a.explore:
                    act[i], hold[i] = rng.integers(len(ACTIONS)), rng.integers(2, 11)
                else:
                    act[i] = int(np.argmin(np.abs(steers - ex[i])))
            if a.duty < 1:
                time.sleep((time.time() - ts) * (1 / a.duty - 1))
        print(f"episode {ep + 1}/{a.episodes} done, {time.time() - t0:.0f} s", flush=True)
    races.close()
    # Rows are ordered decision-major within an episode; the step that labels a row is the one taken from it.
    np.savez_compressed(os.path.join(a.out, "probe.npz"), groups=np.concatenate(G), pixels=np.concatenate(P),
                        steer=np.concatenate(Y), race=np.concatenate(R), t=np.concatenate(T),
                        names=np.array(names), super_class=np.array(sc, dtype=str),
                        single=np.concatenate(S), single_index=single)


if __name__ == "__main__":
    main()
