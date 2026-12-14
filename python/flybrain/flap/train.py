"""Step C: train a readout to fly the flapping game, and evaluate it on FlappyFly's protocol.

A readout turns what the fly senses into features; a linear Q-learner (FlappyFly's recipe, reimplemented) picks
flap or glide every 40 ms. The brain, its development gains and the eyes stay frozen; only the readout learns.

Readouts (--readout):
  pixels   the ray-cast luminance of every eye column, no brain (the ceiling)
  blind    no senses at all, only the time since the last flap (the floor)
  eye      per-neuron spike counts of the lamina (L1-L5) or T4/T5 (--eye-types), FlappyFly's set-up
  vpn      visual projection neurons (optic lobe outputs), pooled by type and side
  dn       descending neurons, pooled by type and side
Brain readouts see the brain's spikes over the 40 ms before each decision, so the fly acts on what it has seen.

Features: z = the readout's top --pcs principal components (fitted on a calibration flight by the detouring
expert, then whitened and frozen), optionally with the previous decision's z (--history), times 6 Gaussian bins
of the time since the last flap (an efference copy, as in FlappyFly): x = [1, z] (outer) bins.

Learner: Q(x, a) = W[a] . x; SARSA(lambda) online in every game, plus replay of stored transitions from a 30,000
memory (--replay minibatch of 64 per decision); epsilon-greedy with random actions half flap. Reward +1 per pillar,
-1 per crash, plus potential-based shaping from -|gap offset| / 100 (none on the crash step itself). Curriculum: easy
gaps (shift 30) until the last 20 lives average --promote pillars, then the training setting (shift 60).

  train: python flap/train.py --readout pixels --out results/flap/train/pixels_s0
  eval:  python flap/train.py --eval results/flap/train/pixels_s0/readout.pt --out results/flap/train/pixels_s0/eval
"""

from __future__ import annotations

import argparse
import itertools
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import connectome  # noqa: E402
import lif  # noqa: E402
from develop import load_gains, wiring  # noqa: E402
from game import EASY, ORIGINAL, TRAINING, Detours, Game  # noqa: E402
from probe_record import groups  # noqa: E402
from view import FlapEyes  # noqa: E402

BRAIN_READOUTS = ("eye", "vpn", "dn")
BIN_CENTRES_MS = (0.0, 80.0, 160.0, 240.0, 320.0, 400.0)
BIN_WIDTH_MS = 60.0
TRAIN_SEED0 = 100000  # layout of training life k: TRAIN_SEED0 + k ("training layouts" = the first 30)
UNSEEN_SEED0 = 99  # never trained on, as in step A
CALIB_SEED0 = 60000


class Senses:
    """Runs the eyes (and brain) alongside the games; gives each decision's raw readout vector (b x m)."""

    def __init__(self, a, n: int, dev):
        self.a, self.n, self.dev = a, n, dev
        self.brain = None
        real = connectome.load()
        self.eyes = FlapEyes(real, a.inputs, max_rate=a.max_rate, device=dev)
        if a.readout in BRAIN_READOUTS:
            conn, wgain = wiring(real, a.wiring)
            prm = lif.Params()
            self.brain = lif.Brain(conn.matrix(prm.w_syn * wgain, dev), n, prm)
            if a.gains:
                self.brain.gain.copy_(load_gains(a.gains, conn.n, dev))
            self.steps = round(8.0 / prm.dt)
            cells = real.cells.reset_index(drop=True)
            if a.readout == "eye":
                types = cells["type"].fillna("").astype(str)
                self.pick = torch.tensor(np.flatnonzero(types.isin(a.eye_types.split(",")).to_numpy()), device=dev)
                self.gid = None
            else:
                names, gid, sc = groups(cells)
                want = {"vpn": "visual_projection", "dn": "descending"}[a.readout]
                keep = np.flatnonzero(sc == want)
                self.gid = torch.tensor(gid, device=dev)
                self.gsize = torch.bincount(self.gid, minlength=len(names)).float()
                self.pick = torch.tensor(keep, device=dev)
        self.acc = None

    def warm(self, g: Game, seconds: float) -> None:
        if self.brain is not None:
            for _ in range(round(seconds / 0.008)):
                self.brain.run(self.eyes.rates(g), self.steps)

    def window(self, g: Game) -> None:
        """Run 40 ms of game (5 eye frames of 8 ms), accumulating the brain's spikes for the next decision."""
        if self.brain is None:
            g.advance(40)
            return
        acc = None
        for _ in range(5):
            c = self.brain.run(self.eyes.rates(g), self.steps)
            acc = c if acc is None else acc + c
            g.advance(8)
        self.acc = acc

    def raw(self, g: Game) -> torch.Tensor:
        r = self.a.readout
        if r == "blind":
            return torch.zeros(self.n, 0, device=self.dev)
        if r == "pixels":
            return self.eyes.luminance(g).mean(-1)
        if self.acc is None:
            self.window(g)  # first decision: give the brain a window to look
        if r == "eye":
            return self.acc[self.pick].T.float()
        pooled = torch.zeros(len(self.gsize), self.n, device=self.dev).index_add_(0, self.gid, self.acc)
        return (pooled / self.gsize[:, None])[self.pick].T


class Features:
    """Whitened principal components of the raw readout, with history, times the time-since-flap bins."""

    def __init__(self, state: dict | None, k: int, history: bool, dev):
        self.dev, self.k, self.history = dev, k, history
        self.state = state

    @staticmethod
    def fit(X: torch.Tensor, k: int) -> dict:
        mu, sd = X.mean(0), X.std(0) + 1e-3
        Z = (X - mu) / sd
        k = min(k, Z.shape[1], Z.shape[0] - 1)
        if k == 0:
            return {"mu": mu, "sd": sd, "P": torch.zeros(X.shape[1], 0, device=X.device), "k": 0}
        U, S, Vh = torch.linalg.svd(Z.cpu(), full_matrices=False)  # on the CPU: the eye readout is 8,000 wide
        S, Vh = S.to(X.device), Vh[:k].to(X.device)
        P = Vh.T / (S[:k] / (Z.shape[0] - 1) ** 0.5)[None]
        ev = (S ** 2) / (S ** 2).sum()
        return {"mu": mu, "sd": sd, "P": P, "k": k, "explained": float(ev[:k].sum())}

    def z(self, raw: torch.Tensor) -> torch.Tensor:
        s = self.state
        return (((raw - s["mu"]) / s["sd"]) @ s["P"]).clamp(-5, 5)

    @property
    def dim(self) -> int:
        kz = self.state["k"] * (2 if self.history else 1)
        return (1 + kz) * len(BIN_CENTRES_MS)

    def x(self, z: torch.Tensor, zprev: torch.Tensor, since_flap: torch.Tensor) -> torch.Tensor:
        c = torch.tensor(BIN_CENTRES_MS, device=self.dev)
        s = since_flap.clamp(max=600.0)[:, None]
        bins = torch.exp(-0.5 * ((s - c[None]) / BIN_WIDTH_MS) ** 2)
        bins = bins / bins.sum(1, keepdim=True)
        parts = [torch.ones(len(z), 1, device=self.dev), z] + ([zprev] if self.history else [])
        base = torch.cat(parts, 1)
        return (base[:, :, None] * bins[:, None, :]).flatten(1)


def calibrate(a, senses: Senses, n: int, dev) -> dict:
    """Fly the detouring expert for --calib-s seconds and fit the readout's principal components."""
    g = Game(n, TRAINING, device=dev)
    seed = CALIB_SEED0
    g.reset(range(n), range(seed, seed + n))
    seed += n
    pilot = Detours(n, seed=11, device=dev)
    senses.warm(g, a.warm)
    rows = []
    for _ in range(round(a.calib_s / 0.04)):
        rows.append(senses.raw(g))
        g.flap(pilot(g) & ~g.done)
        senses.window(g)
        if g.done.any():
            ix = torch.nonzero(g.done).flatten().tolist()
            g.reset(ix, range(seed, seed + len(ix)))
            seed += len(ix)
    X = torch.cat(rows)
    st = Features.fit(X, a.pcs)
    print(f"calibrated on {len(X)} decisions: {X.shape[1]} raw features -> {st['k']} components"
          + (f" ({st['explained']:.0%} of variance)" if st["k"] else ""), flush=True)
    return st


def potential(g: Game) -> torch.Tensor:
    return -g.gap_offset().abs() / 100.0


class Learner:
    def __init__(self, dim: int, a, dev, W: torch.Tensor | None = None):
        self.a, self.dev = a, dev
        self.W = torch.zeros(2, dim, device=dev) if W is None else W.to(dev)
        self.M = a.memory
        self.mx = torch.zeros(self.M, dim, device=dev, dtype=torch.float16)
        self.mx2 = torch.zeros(self.M, dim, device=dev, dtype=torch.float16)
        self.ma = torch.zeros(self.M, dtype=torch.long, device=dev)
        self.ma2 = torch.zeros(self.M, dtype=torch.long, device=dev)
        self.mr = torch.zeros(self.M, device=dev)
        self.md = torch.zeros(self.M, device=dev)
        self.mn, self.mp = 0, 0
        self.e = None

    def q(self, x):
        return x @ self.W.T

    def act(self, x, eps: float, gen) -> torch.Tensor:
        a = self.q(x).argmax(1)
        if eps > 0:
            rnd = torch.rand(len(x), device=self.dev, generator=gen) < eps
            coin = (torch.rand(len(x), device=self.dev, generator=gen) < 0.5).long()
            a = torch.where(rnd, coin, a)
        return a

    def lspi(self, iters: int = 3) -> None:
        """Least-squares policy iteration (Lagoudakis and Parr 2003) over the whole memory: solve for the greedy
        policy's Q exactly, a few times, instead of stepping towards it."""
        n, F = self.mn, self.W.shape[1]
        X, X2 = self.mx[:n].float(), self.mx2[:n].float()
        A, R, D = self.ma[:n], self.mr[:n], self.md[:n]
        rows = torch.arange(n, device=self.dev)
        Phi = torch.zeros(n, 2, F, device=self.dev)
        Phi[rows, A] = X
        Phi = Phi.flatten(1)
        b = Phi.T @ R
        AA = Phi.T @ Phi
        ridge = self.a.ridge * torch.eye(2 * F, device=self.dev) * (AA.diagonal().mean() + 1e-6)
        for _ in range(iters):
            A2 = self.q(X2).argmax(1)
            Phi2 = torch.zeros(n, 2, F, device=self.dev)
            Phi2[rows, A2] = X2 * (1 - D)[:, None]
            M = AA - self.a.gamma * (Phi.T @ Phi2.flatten(1)) + ridge
            self.W = torch.linalg.solve(M, b).view(2, F)
            del Phi2

    def update(self, x, a, r, x2, a2, done, lr: float):
        """Online SARSA(lambda) for every game, then a replay minibatch (or, with --learner lspi, store the
        transition and re-solve every --solve-every decisions)."""
        a_ = self.a
        b = len(x)
        if a_.learner == "lspi":
            ix = (self.mp + torch.arange(b, device=self.dev)) % self.M
            self.mx[ix], self.mx2[ix] = x.half(), x2.half()
            self.ma[ix], self.ma2[ix], self.mr[ix], self.md[ix] = a, a2, r, done
            self.mp = (self.mp + b) % self.M
            self.mn = min(self.mn + b, self.M)
            self.steps = getattr(self, "steps", 0) + 1
            if self.mn >= 500 and self.steps % a_.solve_every == 0:
                self.lspi()
            return 0.0
        if self.e is None:
            self.e = torch.zeros(b, 2, x.shape[1], device=self.dev)
        q = self.q(x).gather(1, a[:, None])[:, 0]
        q2 = self.q(x2).gather(1, a2[:, None])[:, 0] * (1 - done)
        delta = r + a_.gamma * q2 - q
        self.e.mul_(a_.gamma * a_.lam)
        self.e[torch.arange(b), a] += x
        self.W += lr * torch.einsum("b,baf->af", delta, self.e) / b
        self.e[done.bool()] = 0.0
        # memory
        ix = (self.mp + torch.arange(b, device=self.dev)) % self.M
        self.mx[ix], self.mx2[ix] = x.half(), x2.half()
        self.ma[ix], self.ma2[ix], self.mr[ix], self.md[ix] = a, a2, r, done
        self.mp = (self.mp + b) % self.M
        self.mn = min(self.mn + b, self.M)
        if a_.replay and self.mn > 1000:
            j = torch.randint(0, self.mn, (a_.replay,), device=self.dev)
            X, X2 = self.mx[j].float(), self.mx2[j].float()
            A, A2 = self.ma[j], self.ma2[j]
            d = self.mr[j] + a_.gamma * self.q(X2).gather(1, A2[:, None])[:, 0] * (1 - self.md[j]) \
                - self.q(X).gather(1, A[:, None])[:, 0]
            G = torch.zeros_like(self.W).index_add_(0, A, d[:, None] * X)
            self.W += lr * G / a_.replay
        return float(delta.abs().mean())


def run_lives(a, senses, feats, learner, g, seeds, n_lives, eps_fn, train: bool, log=None, blind=False, gen=None,
              promote=None, stop=None):
    """Play until `n_lives` lives have ended; game slots restart on the next seed from `seeds`. Returns scores."""
    n = g.n
    seeds = iter(seeds)
    started = 0
    g.reset(range(n), [next(seeds) for _ in range(n)])
    started += n
    senses.eyes.reset()
    life_of = list(range(n))
    scores = []
    k = feats.state["k"]
    zprev = torch.zeros(n, k, device=g.dev)
    raw = senses.raw(g)
    z = feats.z(raw) if not blind else torch.zeros(n, k, device=g.dev)
    x = feats.x(z, zprev, g.since_flap)
    act = learner.act(x, eps_fn(0) if train else 0.0, gen)
    lr = a.lr / (1 + feats.state["k"] * (2 if feats.history else 1))
    decisions = torch.zeros(n, device=g.dev)
    t0 = time.time()
    while (len(scores) < n_lives) if stop is None else not stop():
        phi = potential(g)
        sc0 = g.score.clone()
        g.flap(act.bool() & ~g.done)
        senses.window(g)
        decisions += 1
        done = g.done.clone()
        rew = (g.score - sc0) - g.crashed.float() * done.float()
        if train:
            rew = rew + torch.where(done, torch.zeros_like(phi), a.gamma * potential(g) - phi)
        ended = torch.nonzero(done).flatten().tolist()
        for i in ended:
            scores.append(int(g.score[i]))
            if log is not None:
                log(life_of[i], int(g.score[i]), int(decisions[i]), int(g.seeds[i]), time.time() - t0)
        if ended:
            new = [next(seeds) for _ in ended]
            g.reset(ended, new)
            senses.eyes.reset(ended)
            for i in ended:
                life_of[i] = started
                started += 1
            decisions[ended] = 0
            if promote is not None:
                promote(scores)
        zprev = torch.where(done[:, None], torch.zeros_like(z), z)
        raw = senses.raw(g)
        z = feats.z(raw) if not blind else torch.zeros_like(z)
        x2 = feats.x(z, zprev, g.since_flap)
        act2 = learner.act(x2, eps_fn(len(scores)) if train else 0.0, gen)
        if train:
            learner.update(x, act, rew, x2, act2, done.float(), lr)
        x, act = x2, act2
    return scores


def summary(name, s) -> dict:
    s = np.asarray(s[:30])
    return {"condition": name, "lives": len(s), "mean": round(float(s.mean()), 2), "median": float(np.median(s)),
            "best": int(s.max()), "at_cap": int((s >= 79).sum()), "at_zero": int((s == 0).sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--readout", choices=("pixels", "blind") + BRAIN_READOUTS, default="pixels")
    p.add_argument("--eval", help="a readout.pt to evaluate (greedy, 30 lives per condition) instead of training")
    p.add_argument("--conditions", default="training,unseen,original,blind")
    p.add_argument("--wiring", default="flywire")
    p.add_argument("--gains", help="develop.py gains for brain readouts")
    p.add_argument("--inputs", default="photoreceptors")
    p.add_argument("--max-rate", type=float, default=60.0)
    p.add_argument("--eye-types", default="L1,L2,L3,L4,L5")
    p.add_argument("--pcs", type=int, default=64)
    p.add_argument("--history", action="store_true", help="also give the previous decision's components")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lives", type=int, default=1000)
    p.add_argument("--learner", choices=("sarsa", "lspi"), default="sarsa")
    p.add_argument("--solve-every", type=int, default=50, help="lspi: decisions between solves")
    p.add_argument("--ridge", type=float, default=1e-3, help="lspi: ridge, relative to the mean diagonal")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.94)
    p.add_argument("--lam", type=float, default=0.8)
    p.add_argument("--replay", type=int, default=64)
    p.add_argument("--memory", type=int, default=30000)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--eps-lives", type=int, default=600, help="epsilon falls linearly to 0 over this many lives")
    p.add_argument("--promote", type=float, default=20.0, help="mean of last 20 lives to leave the easy gaps")
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--calib-s", type=float, default=20.0)
    p.add_argument("--warm", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-share", type=float, default=0.3)
    p.add_argument("--resume", action="store_true",
                   help="carry on from OUT/readout.pt and OUT/lives.csv (the replay memory starts empty)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(1000 + a.seed)

    if a.eval:
        ck = torch.load(a.eval, weights_only=False)
        train_args = ck["args"]
        for key in ("readout", "wiring", "gains", "inputs", "max_rate", "eye_types", "pcs", "history"):
            setattr(a, key, train_args[key])
        senses = Senses(a, a.batch, dev)
        feats = Features({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ck["features"].items()},
                         a.pcs, a.history, dev)
        learner = Learner(feats.dim, a, dev, W=ck["W"])
        learner.mx = learner.mx2 = None  # no memory needed
        rows = []
        for cond in a.conditions.split(","):
            rules = ORIGINAL if cond == "original" else TRAINING
            seed0 = TRAIN_SEED0 if cond in ("training", "blind") else UNSEEN_SEED0
            g = Game(a.batch, rules, device=dev)
            senses.warm(g, a.warm)
            # 30 fixed lives: one per seed, in order; extra slots play spare seeds that aren't counted
            # spares never run out: while a good life plays to the cap, the other slots can go through many
            seeds = itertools.chain(range(seed0, seed0 + 30), itertools.count(seed0 + 10_000))
            got = {}

            def log(life, score, dec, seed, el, got=got):
                if seed < seed0 + 30:
                    got[seed] = score
            t0 = time.time()
            run_lives(a, senses, feats, learner, g, seeds, 0, lambda _: 0.0, False, log=log,
                      blind=(cond == "blind"), stop=lambda got=got: len(got) >= 30)
            s = [got[k] for k in sorted(got)]
            row = summary(cond, s)
            row["minutes"] = round((time.time() - t0) / 60, 1)
            rows.append(row)
            print(row, flush=True)
            with open(os.path.join(a.out, f"{cond}_scores.json"), "w") as f:
                json.dump({str(k): v for k, v in sorted(got.items())}, f)
        with open(os.path.join(a.out, "eval.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return

    senses = Senses(a, a.batch, dev)
    ck, kept, seed_next = None, [], TRAIN_SEED0
    if a.resume:
        ck = torch.load(os.path.join(a.out, "readout.pt"), weights_only=False)
        with open(os.path.join(a.out, "lives.csv"), newline="") as f:
            kept = list(csv.reader(f))[1:][:ck["lives"]]
        assert len(kept) == ck["lives"], f"lives.csv has {len(kept)} rows, the checkpoint {ck['lives']}"
        seed_next = max([int(r[3]) for r in kept] + [TRAIN_SEED0]) + 1_000  # past any seed already dealt
        st = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ck["features"].items()}
        print(f"resuming at life {ck['lives']} ({ck['stage']['name']}), new seeds from {seed_next}", flush=True)
    else:
        st = calibrate(a, senses, a.batch, dev) if a.readout != "blind" else Features.fit(torch.zeros(10, 0, device=dev), 0)
    feats = Features(st, a.pcs, a.history, dev)
    learner = Learner(feats.dim, a, dev, W=ck["W"] if ck else None)
    print(f"{a.readout}: {feats.dim} features, {a.batch} games at once", flush=True)
    stage = dict(ck["stage"]) if ck else {"name": "training" if a.no_curriculum else "easy", "at": 0}
    g = Game(a.batch, TRAINING if stage["name"] == "training" else EASY, device=dev)

    def promote(_):
        scores = scores_box
        if stage["name"] == "easy" and len(scores) >= 20 and np.mean(scores[-20:]) >= a.promote:
            stage["name"], stage["at"] = "training", len(scores)
            g.r = TRAINING
            print(f"life {len(scores)}: promoted to the training setting", flush=True)

    f = open(os.path.join(a.out, "lives.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["life", "score", "decisions", "seed", "stage", "eps", "seconds"])
    w.writerows(kept)
    scores_box = [int(r[1]) for r in kept]
    done0 = len(kept)

    def eps_fn(n_done):  # n_done counts this run's lives; scores_box holds every life
        return max(0.0, a.eps * (1 - (done0 + n_done) / a.eps_lives))

    def save(tag="readout"):
        torch.save({"W": learner.W.cpu(), "features": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in st.items()},
                    "args": vars(a), "lives": len(scores_box), "stage": stage}, os.path.join(a.out, f"{tag}.pt"))

    def log(life, score, dec, seed, el):
        scores_box.append(score)
        w.writerow([done0 + life, score, dec, seed, stage["name"], round(eps_fn(len(scores_box) - done0), 4), round(el, 1)])
        if len(scores_box) % 20 == 0:
            f.flush()
            last = scores_box[-20:]
            print(f"life {len(scores_box)} ({el / 60:.1f} min, {stage['name']}): last 20 mean {np.mean(last):.1f}, "
                  f"best {max(last)}, eps {eps_fn(len(scores_box) - done0):.3f}", flush=True)
        if len(scores_box) % 100 == 0:
            save()

    run_lives(a, senses, feats, learner, g, iter(range(seed_next, seed_next + 10_000_000)), a.lives - done0, eps_fn,
              True, log=log, gen=gen, promote=promote)
    f.close()
    save()
    print(f"done: {len(scores_box)} lives, readout in {a.out}/readout.pt", flush=True)


if __name__ == "__main__":
    main()
