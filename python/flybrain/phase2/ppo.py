"""Phase 2: train a readout on the frozen FlyWire brain by PPO to drive one SuperTuxKart track.

The loop, per decision (0.1 s of game time), for N races at once (stkenv.Races, one brain per batch
column):
  frame -> eyes (eyes.py: edge and change contrast onto --inputs, at up to --max-rate Hz)
        -> the frozen brain, --window-ms of biological time (lif.py; --wiring flywire or shuffle<k>)
        -> every descending neuron's spike count, pooled by cell type and side (about 950 groups),
           plus an exponential average of them (keeping --ema of the last), normalised by running
           statistics (which also take out the left/right bias phase 1 found)
        -> a linear policy over the plan's discrete actions (stkenv.ACTIONS) and a linear value head.
The brain, its wiring and the encoder stay frozen; only the readout (policy and value) learns.

PPO (Schulman et al. 2017) with GAE: --rollout decisions per race per update, --epochs passes in
minibatches of --minibatch. Every update appends a row to OUT/train.csv; finished races go to
OUT/episodes.csv; OUT/readout.pt holds the latest readout and its normaliser.

  data/flyvis-env/Scripts/python.exe -I -W ignore python/flybrain/phase2/ppo.py --out results/phase2/flywire

Evaluate (greedy actions, fresh seeds, until --laps laps or --decisions decisions):
  ... ppo.py --eval results/phase2/flywire/readout.pt --races 4 --out results/phase2/flywire/eval
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from eyes import Eyes  # noqa: E402
from stkenv import ACTION_NAMES, ACTIONS, Races  # noqa: E402


class DNFeatures:
    """Descending-neuron spike counts (n x b) to per-(type, side) mean rates (b x G)."""

    def __init__(self, conn: connectome.Connectome, dev):
        c = conn.cells
        dn = c[c["super_class"].eq("descending")].copy()
        dn["key"] = dn["type"].fillna("untyped").astype(str) + "_" + dn["side"].fillna("na").astype(str)
        keys = sorted(dn["key"].unique())
        self.names = keys
        gid = dn["key"].map({k: i for i, k in enumerate(keys)}).to_numpy()
        self.idx = torch.tensor(dn.index.to_numpy(), device=dev)
        self.gid = torch.tensor(gid, device=dev)
        self.size = torch.bincount(self.gid).float()
        self.g = len(keys)

    def __call__(self, counts: torch.Tensor, ms: float) -> torch.Tensor:
        out = torch.zeros(self.g, counts.shape[1], device=counts.device)
        out.index_add_(0, self.gid, counts[self.idx])
        return (out / self.size[:, None] * (1000.0 / ms)).T  # Hz


class Normaliser:
    def __init__(self, dim: int, dev):
        self.mean = torch.zeros(dim, device=dev)
        self.var = torch.ones(dim, device=dev)
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        tot = self.count + n
        d = m - self.mean
        self.mean = self.mean + d * n / tot
        self.var = (self.var * self.count + v * n + d.pow(2) * self.count * n / tot) / tot
        self.count = tot

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-3)).clamp(-5, 5)

    def state(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, s):
        self.mean, self.var, self.count = s["mean"], s["var"], s["count"]


class Readout(nn.Module):
    def __init__(self, dim: int, actions: int):
        super().__init__()
        self.pi = nn.Linear(dim, actions)
        self.v = nn.Linear(dim, 1)
        nn.init.normal_(self.pi.weight, std=0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)

    def forward(self, x):
        return self.pi(x), self.v(x).squeeze(-1)


class PixelAgent:
    """The no-brain baseline: the readout sees the view itself (pooled 2 x 2) and its frame-to-frame
    change, plus their exponential averages, in place of descending-neuron rates."""

    def __init__(self, a, n: int, dev):
        self.ema_keep, self.dev = a.ema, dev
        vw, vh = (int(v) for v in a.view.split("x"))
        self.g = 2 * (vw // 2) * (vh // 2)
        self.dim = 2 * self.g
        self.ema = torch.zeros(n, self.g, device=dev)
        self.prev = None
        self.names = []

    def reset(self, i: int, frame: np.ndarray) -> None:
        self.ema[i] = 0
        if self.prev is not None:
            self.prev[i] = torch.nn.functional.avg_pool2d(torch.tensor(frame, device=self.dev)[None], 2)[0]

    def observe(self, frames: np.ndarray) -> torch.Tensor:
        img = torch.nn.functional.avg_pool2d(torch.tensor(frames, dtype=torch.float32, device=self.dev), 2)
        change = (img - self.prev).abs() if self.prev is not None else torch.zeros_like(img)
        self.prev = img
        r = torch.cat([img.flatten(1), change.flatten(1)], 1)
        self.ema = self.ema_keep * self.ema + (1 - self.ema_keep) * r
        self.last = torch.cat([r, self.ema], 1)
        return self.last


def make_agent(a, n: int, dev):
    return PixelAgent(a, n, dev) if a.wiring == "none" else Agent(a, n, dev)


class Agent:
    """Everything between the frames and the readout's input."""

    def __init__(self, a, n: int, dev):
        real = connectome.load()
        conn = real if a.wiring == "flywire" else real.shuffled(1000 + int(a.wiring.removeprefix("shuffle")))
        self.prm = lif.Params()
        self.brain = lif.Brain(conn.matrix(self.prm.w_syn * a.gain, dev), n, self.prm)
        vw, vh = (int(v) for v in a.view.split("x"))
        self.eyes = Eyes(real, a.inputs, (vw, vh), a.max_rate, device=dev)
        self.dn = DNFeatures(real, dev)
        self.steps = round(a.window_ms / self.prm.dt)
        self.ms = self.steps * self.prm.dt
        self.ema_keep = a.ema
        self.ema = torch.zeros(n, self.dn.g, device=dev)
        self.dim = 2 * self.dn.g
        self.names = self.dn.names
        self.dev = dev

    def reset(self, i: int, frame: np.ndarray) -> None:
        self.brain.reset_columns([i])
        self.ema[i] = 0
        if self.eyes.prev is not None:
            self.eyes.prev[i] = torch.tensor(frame, device=self.dev)

    def observe(self, frames: np.ndarray) -> torch.Tensor:
        """Run the brain on the frames; return the raw features (b x 2G)."""
        img = torch.tensor(frames, dtype=torch.float32, device=self.dev)
        counts = self.brain.run(self.eyes.rates(img), self.steps)
        r = self.dn(counts, self.ms)
        self.ema = self.ema_keep * self.ema + (1 - self.ema_keep) * r
        self.last = torch.cat([r, self.ema], 1)
        return self.last


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--track", default="lighthouse")
    p.add_argument("--wiring", default="flywire", help="flywire, shuffle<k>, or none (the no-brain pixel baseline)")
    p.add_argument("--inputs", default="t4t5")
    p.add_argument("--max-rate", type=float, default=20.0)
    p.add_argument("--view", default="32x24")
    p.add_argument("--window-ms", type=float, default=20.0)
    p.add_argument("--ema", type=float, default=0.7)
    p.add_argument("--races", type=int, default=8)
    p.add_argument("--decisions", type=int, default=600, help="race length in decisions (0.1 s each)")
    p.add_argument("--laps", type=float, default=3.0)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--offroad-penalty", type=float, default=0.0, help="reward per decision per metre off the road")
    p.add_argument("--reward-scale", type=float, default=0.1, help="rewards (metres) are multiplied by this for learning")
    p.add_argument("--gain", type=float, default=1.0, help="multiplies every synaptic weight (for matching a control's activity)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--resume", help="a readout.pt to continue from")
    p.add_argument("--eval", help="evaluate this readout.pt instead of training")
    p.add_argument("--gpu-share", type=float, default=0.45)
    p.add_argument("--duty", type=float, default=1.0, help="fraction of the time spent working; the rest is idle")
    return p.parse_args()


def train(a) -> None:
    dev = "cuda"
    n = a.races
    agent = make_agent(a, n, dev)
    model = Readout(agent.dim, len(ACTIONS)).to(dev)
    norm = Normaliser(agent.dim, dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    start_update = 0
    if a.resume:
        ck = torch.load(a.resume, weights_only=False)
        model.load_state_dict(ck["model"])
        norm.load(ck["norm"])
        opt.load_state_dict(ck["opt"])
        start_update = ck["update"]
    races = Races(n, view=a.view, decisions=a.decisions, laps=a.laps, offroad_penalty=a.offroad_penalty)
    seed = [a.seed * 100000 + i * 1000 for i in range(n)]
    frames = races.start_all([(a.track, s) for s in seed])
    if hasattr(agent, "eyes"):
        agent.eyes.reset()
    tf = open(os.path.join(a.out, "train.csv"), "a", newline="")
    tw = csv.writer(tf)
    if os.path.getsize(os.path.join(a.out, "train.csv")) == 0:
        tw.writerow(["update", "samples", "seconds", "episodes", "metres", "laps", "rescues", "reward_per_step",
                     "entropy", "kl", "clipfrac", "value_loss", "explained_var"] + [f"p_{k}" for k in ACTION_NAMES])
    ef = open(os.path.join(a.out, "episodes.csv"), "a")
    t_start = time.time()
    T = a.rollout
    for update in range(start_update, a.updates):
        obs = torch.zeros(T, n, agent.dim, device=dev)
        acts = torch.zeros(T, n, dtype=torch.long, device=dev)
        logp = torch.zeros(T, n, device=dev)
        vals = torch.zeros(T, n, device=dev)
        rews = torch.zeros(T, n, device=dev)
        dones = torch.zeros(T, n, device=dev)
        finished = []
        for t in range(T):
            t0 = time.time()
            raw = agent.observe(frames)
            norm.update(raw)
            x = norm(raw)
            with torch.no_grad():
                logits, v = model(x)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
            obs[t], acts[t], logp[t], vals[t] = x, act, dist.log_prob(act), v
            frames, r, d, infos = races.step(act.cpu().numpy())
            rest(t0, a.duty)
            rews[t] = torch.tensor(r * a.reward_scale, device=dev)
            dones[t] = torch.tensor(d, dtype=torch.float32, device=dev)
            for i in np.flatnonzero(d):
                ep = infos[i]["episode"]
                finished.append(ep)
                ef.write(json.dumps({"update": update, **ep}) + "\n")
                seed[i] += 1
                frames[i] = races.start(i, a.track, seed[i])
                agent.reset(i, frames[i])
        ef.flush()
        with torch.no_grad():
            # Bootstrap from the last observation's features: running the brain on the new frames here
            # would move it on by a window it never acts on.
            _, last_v = model(norm(agent.last))
        # GAE; a race ending by its time limit is treated as terminal (the horizon, 1 / (1 - gamma) = 100
        # decisions, is short next to a 600-decision race).
        adv = torch.zeros(T, n, device=dev)
        gae = torch.zeros(n, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else vals[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rews[t] + a.gamma * nv * nonterm - vals[t]
            gae = delta + a.gamma * a.lam * nonterm * gae
            adv[t] = gae
        ret = adv + vals
        b_obs, b_act, b_logp = obs.reshape(T * n, -1), acts.reshape(-1), logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        kls, clips, vls, ents = [], [], [], []
        for _ in range(a.epochs):
            perm = torch.randperm(T * n, device=dev)
            for k in range(0, T * n, a.minibatch):
                mb = perm[k:k + a.minibatch]
                logits, v = model(b_obs[mb])
                dist = torch.distributions.Categorical(logits=logits)
                nl = dist.log_prob(b_act[mb])
                ratio = (nl - b_logp[mb]).exp()
                adv_mb = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pl = -torch.min(ratio * adv_mb, ratio.clamp(1 - a.clip, 1 + a.clip) * adv_mb).mean()
                vl = (v - b_ret[mb]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pl + a.vf * vl - a.entropy * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - (nl - b_logp[mb])).mean().item())
                    clips.append(((ratio - 1).abs() > a.clip).float().mean().item())
                    vls.append(vl.item())
                    ents.append(ent.item())
        ev = 1 - (b_ret - vals.reshape(-1)).var() / (b_ret.var() + 1e-8)
        probs = torch.bincount(acts.reshape(-1), minlength=len(ACTIONS)).float() / (T * n)
        m = np.mean([e["metres"] for e in finished]) if finished else float("nan")
        lp = np.mean([e["laps"] for e in finished]) if finished else float("nan")
        rs = np.mean([e["rescues"] for e in finished]) if finished else float("nan")
        tw.writerow([update + 1, (update + 1) * T * n, round(time.time() - t_start), len(finished), round(m, 1),
                     round(lp, 2), rs, round(rews.mean().item() / a.reward_scale, 3), round(np.mean(ents), 3), round(np.mean(kls), 4),
                     round(np.mean(clips), 3), round(np.mean(vls), 2), round(ev.item(), 3)]
                    + [round(v, 3) for v in probs.tolist()])
        tf.flush()
        print(f"update {update + 1}: {time.time() - t_start:.0f} s, races {len(finished)} metres {m:.0f} laps {lp:.2f}, "
              f"m/decision {rews.mean().item() / a.reward_scale:.2f}, entropy {np.mean(ents):.2f}, ev {ev.item():.2f}", flush=True)
        torch.save({"model": model.state_dict(), "norm": norm.state(), "opt": opt.state_dict(), "update": update + 1,
                    "args": vars(a), "dn_names": agent.names}, os.path.join(a.out, "readout.pt"))
        if (update + 1) % 25 == 0:
            torch.save({"model": model.state_dict(), "norm": norm.state(), "update": update + 1, "args": vars(a)},
                       os.path.join(a.out, f"readout-{update + 1}.pt"))
    races.close()


def rest(t0: float, duty: float) -> None:
    """Sleep so the brain and the games are busy only a fraction `duty` of the time (leaves the PC usable)."""
    if duty < 1:
        time.sleep((time.time() - t0) * (1 / duty - 1))


def evaluate(a) -> None:
    dev = "cuda"
    ck = torch.load(a.eval, weights_only=False)
    for k in ["wiring", "inputs", "max_rate", "view", "window_ms", "ema", "gain"]:
        setattr(a, k, ck["args"].get(k, 1.0 if k == "gain" else None))
    n = a.races
    agent = make_agent(a, n, dev)
    model = Readout(agent.dim, len(ACTIONS)).to(dev)
    model.load_state_dict(ck["model"])
    norm = Normaliser(agent.dim, dev)
    norm.load(ck["norm"])
    races = Races(n, view=a.view, decisions=a.decisions, laps=a.laps)
    seeds = [777000 + i for i in range(n)]
    frames = races.start_all([(a.track, s) for s in seeds])
    if hasattr(agent, "eyes"):
        agent.eyes.reset()
    done = np.zeros(n, bool)
    results = [None] * n
    while not done.all():
        t0 = time.time()
        x = norm(agent.observe(frames))
        with torch.no_grad():
            act = model(x)[0].argmax(1).cpu().numpy()
        frames, _, d, infos = races.step(act)
        rest(t0, a.duty)
        for i in np.flatnonzero(d & ~done):
            results[i] = infos[i]["episode"]
            done[i] = True
    races.close()
    with open(os.path.join(a.out, "eval.jsonl"), "a") as f:
        for r in results:
            f.write(json.dumps({"readout": a.eval, **r}) + "\n")
            print(f"{r['track']} seed {r['seed']}: {r['metres']:.0f} m, {r['laps']:.2f} laps in {r['decisions'] / 10:.0f} s, "
                  f"rescues {r['rescues']}, finished {r['finished']}", flush=True)


def main() -> None:
    a = args()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    torch.manual_seed(a.seed)
    sys.stdout = sys.stderr
    if a.eval:
        evaluate(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
