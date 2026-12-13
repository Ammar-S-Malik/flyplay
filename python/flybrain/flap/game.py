"""The flapping game: a fly flies right through a row of pillars, each with a gap, and flaps or glides.

Written from scratch to FlappyFly's published rules (baltap/FlappyFly, game and evaluation scripts, read
2026-12-12), so scores compare directly with its results. Values are in the original game's units
(pixels, frames of 1/60 s) and stepped in 1 ms sub-steps:

    world 288 x 512 px, y down, ground at y = 400
    gravity 0.25 px/frame^2, a flap sets the vertical speed to -4.6 px/frame, fall speed at most 10 px/frame
    flaps at least 90 ms apart; pillars scroll left at 2 px/frame (120 px/s)
    the fly sits at x = 70 with radius 10, starting at y = 180
    pillars 52 px wide, fronts 180 px apart, the first front at x = 260
    gap 150 px, its centre moving by uniform +-60 px from one pillar to the next (training settings;
    FlappyFly's "original" settings are 100 px and +-140 px), clamped so each gap edge is at least 60 px
    from the top and from the ground; the first gap is drawn the same way from a centre of 180
    crash: fly bottom (y + 10) at the ground, fly top (y - 10) at y = 0, or, while the fly (x 60..80)
    overlaps a pillar, its vertical extent of 8 px (0.8 x radius) beyond a gap edge
    score: a pillar counts once its right edge passes the fly's left edge (x = 60)
    decisions every 40 ms (flap or glide); lives capped at 120 s, which is 79 pillars

A layout is a seed: pillar k of a game with layout seed s has the same gap whatever else runs. Our layout
generator isn't FlappyFly's, so our seed 99 is not their layout, only the same idea.

N games run side by side as tensors. A finished game (crash or cap) freezes until reset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

FRAME_MS = 1000.0 / 60.0


@dataclass(frozen=True)
class Rules:
    gap: float = 150.0
    shift: float = 60.0
    width: float = 288.0
    height: float = 512.0
    ground: float = 400.0
    gravity: float = 0.25  # px / frame^2
    flap_speed: float = -4.6  # px / frame
    max_fall: float = 10.0  # px / frame
    cooldown_ms: float = 90.0
    scroll: float = 2.0  # px / frame
    fly_x: float = 70.0
    radius: float = 10.0
    start_y: float = 180.0
    pipe_w: float = 52.0
    spacing: float = 180.0
    first_front: float = 260.0
    margin: float = 60.0
    first_centre: float = 180.0
    decision_ms: float = 40.0
    cap_ms: float = 120_000.0
    max_pipes: int = 96  # more than a capped life can reach


TRAINING = Rules()
ORIGINAL = Rules(gap=100.0, shift=140.0)
EASY = Rules(shift=30.0)


def layout(seed: int, r: Rules) -> np.ndarray:
    """Gap centres of every pillar for layout `seed`."""
    rng = np.random.default_rng(seed)
    lo, hi = r.margin + r.gap / 2, r.ground - r.margin - r.gap / 2
    c, out = r.first_centre, np.empty(r.max_pipes)
    for k in range(r.max_pipes):
        c = float(np.clip(c + rng.uniform(-r.shift, r.shift), lo, hi))
        out[k] = c
    return out


class Game:
    def __init__(self, n: int, rules: Rules = TRAINING, device="cpu"):
        self.r, self.n, self.dev = rules, n, torch.device(device)
        z = lambda: torch.zeros(n, device=self.dev)  # noqa: E731
        self.y, self.vy, self.t, self.since_flap, self.score = z(), z(), z(), z(), z()
        self.done = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.crashed = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.centres = torch.zeros(n, rules.max_pipes, device=self.dev)
        self.k = torch.arange(rules.max_pipes, device=self.dev, dtype=torch.float32)
        self.seeds = np.zeros(n, dtype=np.int64)

    def reset(self, idx, seeds) -> None:
        """Start games `idx` (indices) on layouts `seeds`."""
        idx = list(np.atleast_1d(idx))
        for i, s in zip(idx, np.atleast_1d(seeds)):
            self.centres[i] = torch.tensor(layout(int(s), self.r), device=self.dev)
            self.seeds[i] = int(s)
        ix = torch.tensor(idx, device=self.dev)
        self.y[ix] = self.r.start_y
        for x in (self.vy, self.t, self.score):
            x[ix] = 0.0
        self.since_flap[ix] = 1e9
        self.done[ix] = False
        self.crashed[ix] = False

    def fronts(self) -> torch.Tensor:
        """x of every pillar's front (left edge), n x max_pipes."""
        travelled = self.r.scroll * self.t[:, None] / FRAME_MS
        return self.r.first_front + self.r.spacing * self.k[None] - travelled

    def next_pipe(self) -> torch.Tensor:
        """Index of the first pillar whose right edge is still at or right of the fly's left edge."""
        passed = (self.fronts() + self.r.pipe_w < self.r.fly_x - self.r.radius).sum(1)
        return passed.clamp(max=self.r.max_pipes - 1)

    def gap_offset(self) -> torch.Tensor:
        """Next gap's centre minus the fly's y (px): positive when the gap is below the fly."""
        c = self.centres.gather(1, self.next_pipe()[:, None])[:, 0]
        return c - self.y

    def can_flap(self) -> torch.Tensor:
        return self.since_flap >= self.r.cooldown_ms

    def flap(self, want: torch.Tensor) -> torch.Tensor:
        """Flap in the games where `want` is set and the cooldown allows; returns where it happened."""
        did = want.to(self.dev).bool() & self.can_flap() & ~self.done
        self.vy[did] = self.r.flap_speed
        self.since_flap[did] = 0.0
        return did

    def advance(self, ms: int) -> None:
        """Run `ms` 1 ms sub-steps; crashes and the cap end games."""
        r = self.r
        dtf = 1.0 / FRAME_MS
        for _ in range(int(ms)):
            live = ~self.done
            if not live.any():
                return
            vy = torch.clamp(self.vy + r.gravity * dtf, max=r.max_fall)
            self.vy = torch.where(live, vy, self.vy)
            self.y = torch.where(live, self.y + self.vy * dtf, self.y)
            self.t = torch.where(live, self.t + 1, self.t)
            self.since_flap = torch.where(live, self.since_flap + 1, self.since_flap)
            fr = self.fronts()
            self.score = torch.where(live, (fr + r.pipe_w < r.fly_x - r.radius).sum(1).float(), self.score)
            over = (fr < r.fly_x + r.radius) & (fr + r.pipe_w > r.fly_x - r.radius)
            ext = 0.8 * r.radius
            top, bot = self.centres - r.gap / 2, self.centres + r.gap / 2
            hit = (over & ((self.y[:, None] - ext < top) | (self.y[:, None] + ext > bot))).any(1)
            hit |= (self.y + r.radius >= r.ground) | (self.y - r.radius <= 0)
            crash = live & hit
            self.crashed |= crash
            self.done |= crash | (live & (self.t >= r.cap_ms))

    def step(self, want: torch.Tensor) -> None:
        """One decision: flap or glide, then 40 ms."""
        self.flap(want)
        self.advance(round(self.r.decision_ms))


def expert(g: Game, margin: float = 25.0, lookahead_ms: float = 40.0) -> torch.Tensor:
    """The scripted player: flap when, gliding for `lookahead_ms`, the fly would end up more than `margin`
    px below the next gap's centre."""
    r = g.r
    f = lookahead_ms / FRAME_MS
    y_next = g.y + g.vy * f + 0.5 * r.gravity * f * f
    c = g.centres.gather(1, g.next_pipe()[:, None])[:, 0]
    return y_next > c + margin


class Detours:
    """The expert aiming off-centre, so the fly is also seen above and below the gap (for development and probes).

    Each game aims at the gap's centre plus an offset; with probability `p` per decision the offset jumps to a new
    value, uniform in +-`size` px. Crashes are part of it: callers restart finished games."""

    def __init__(self, n: int, size: float = 50.0, p: float = 0.03, seed: int = 0, device="cpu"):
        self.size, self.p = size, p
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.dev = device
        self.offset = torch.zeros(n, device=device)

    def __call__(self, g: Game) -> torch.Tensor:
        jump = torch.rand(g.n, generator=self.gen, device=self.dev) < self.p
        new = (torch.rand(g.n, generator=self.gen, device=self.dev) * 2 - 1) * self.size
        self.offset = torch.where(jump, new, self.offset)
        r = g.r
        f = 40.0 / FRAME_MS
        y_next = g.y + g.vy * f + 0.5 * r.gravity * f * f
        c = g.centres.gather(1, g.next_pipe()[:, None])[:, 0]
        return y_next > c + self.offset + 25.0
