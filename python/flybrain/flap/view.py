"""The flapping game as the fly sees it: the world ray-cast into each eye column, then Poisson rates per input neuron.

The 2D game is extruded into 3D, as in FlappyFly: the fly at (x, y, z) = (70, y, 0) facing +x, pillars 52 px
long in x and 200 px deep in z (z from -100 to 100) with the gap cut through them, a striped ground plane at
y = 400 and a bright sky. y points down, as in the game.

Each eye column gets a viewing direction from its place in FlyWire's column lattice (eyes.py's layout:
h, v scaled to -1..1 per eye):
    elevation = 70 deg * v                         (-70 to +70; +v is dorsal, see below)
    azimuth   = -15 deg + 175 deg * (h + 1) / 2    (-15 = just across the midline in front, 160 = behind)
on the eye's own side. The world is the same on both sides of the fly, so both eyes see mirror images.
Five rays per column (the centre and 2.5 deg up, down, forward and back), as in FlappyFly.

**Which way is up.** The dorsal rim area columns (R7/R8 cells with 5 or more synapses onto DmDRA1/DmDRA2)
lie at v = +9 on average (lattice v from -14.5 to 14.5) in both eyes, so +v is dorsal, as eyes.py assumes.
Which way h points (front or back) isn't settled: the eye's outline is the same way round in both eyes, so h
means the same in each, but the tables don't say whether +h is anterior. `flip_h` turns it round.

Rates follow eyes.py's rule, on the column instead of a pixel grid:
    rate = max_rate * clip(contrast_gain * edge + change_gain * |lum - previous lum|, 0, 1)
where `lum` is the column's mean over its 5 rays and `edge` is their range (max - min): a column straddling
an edge sees both sides of it.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eyes import INPUT_SETS, columns  # noqa: E402

SKY, PILLAR, GROUND_A, GROUND_B = 1.0, 0.12, 0.35, 0.6
STRIPE = 24.0  # px, ground stripe period
PILLAR_DEPTH = 100.0  # half depth in z
PILLAR_TOP = -2000.0  # upper pillars reach far above the screen
ELEV, AZ0, AZ_SPAN, ACCEPT = 70.0, -15.0, 175.0, 2.5


def lattice(cols, flip_h: bool = False, flip_v: bool = False):
    """Per row of `cols`: (h, v) scaled to -1..1 within each eye, and whether it's the right eye."""
    h = (cols["q"] - cols["p"]).to_numpy(float) * np.sqrt(3) / 2
    v = (cols["p"] + cols["q"]).to_numpy(float) / 2
    right = cols["hemisphere"].eq("right").to_numpy()
    hn, vn = np.zeros(len(cols)), np.zeros(len(cols))
    for m in (right, ~right):
        hn[m] = 2 * (h[m] - h[m].min()) / (h[m].max() - h[m].min()) - 1
        vn[m] = 2 * (v[m] - v[m].min()) / (v[m].max() - v[m].min()) - 1
    return (-hn if flip_h else hn), (-vn if flip_v else vn), right


class FlapEyes:
    def __init__(self, conn, input_set: str = "t4t5", max_rate: float = 50.0, contrast_gain: float = 1.5,
                 change_gain: float = 4.0, flip_h: bool = False, flip_v: bool = False, device="cuda"):
        cols = columns()
        cols = cols[cols["type"].isin(INPUT_SETS[input_set]) & cols["root_id"].isin(conn.root_ids)]
        key = cols["hemisphere"] + ":" + cols["column_id"].astype(str)
        uniq = cols.assign(key=key).drop_duplicates("key").reset_index(drop=True)
        hn, vn, right = lattice(uniq, flip_h, flip_v)
        self.col_h, self.col_v, self.col_right = hn, vn, right
        self.col_of_neuron = torch.tensor(uniq.reset_index().set_index("key").loc[key.to_numpy(), "index"].to_numpy(),
                                          device=device)
        self.idx = torch.tensor(conn.index(cols["root_id"].to_numpy()), device=device)
        el = np.radians(ELEV * vn)
        az = np.radians(AZ0 + AZ_SPAN * (hn + 1) / 2)
        a = np.radians(ACCEPT)
        offs = [(0, 0), (a, 0), (-a, 0), (0, a), (0, -a)]
        d = []
        for de, da in offs:
            e, z = el + de, az + da
            d.append(np.stack([np.cos(e) * np.cos(z), -np.sin(e), np.cos(e) * np.sin(z)], -1))
        self.dirs = torch.tensor(np.stack(d, 1), dtype=torch.float32, device=device)  # C x 5 x 3
        self.n, self.ncol, self.dev = conn.n, len(uniq), torch.device(device)
        self.max_rate, self.cg, self.dg = max_rate, contrast_gain, change_gain
        self.prev = None

    def reset(self, idx=None) -> None:
        if idx is None or self.prev is None:
            self.prev = None
        else:
            self.prev[idx] = float("nan")

    @torch.no_grad()
    def luminance(self, g) -> torch.Tensor:
        """Ray-cast luminance, b x columns x 5 rays, for the games' current state."""
        r = g.r
        b = g.n
        y = g.y.to(self.dev)
        d = self.dirs[None]  # 1 x C x 5 x 3
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        ox = torch.full((b, 1, 1), r.fly_x, device=self.dev)
        oy = y[:, None, None]
        inf = torch.tensor(float("inf"), device=self.dev)
        best = torch.full((b,) + dx.shape[1:], float("inf"), device=self.dev)
        lum = torch.full_like(best, SKY)
        # Ground plane.
        tg = torch.where(dy > 1e-6, (r.ground - oy) / dy.clamp(min=1e-6), inf)
        hit_x = ox + tg * dx
        travelled = (r.scroll * g.t.to(self.dev) / (1000.0 / 60.0))[:, None, None]
        stripe = torch.where(torch.remainder(hit_x + travelled, STRIPE) < STRIPE / 2, GROUND_A, GROUND_B)
        lum = torch.where(tg < best, stripe, lum)
        best = torch.minimum(best, tg)
        # Pillars near the fly: from the one just passed to four ahead.
        fronts = g.fronts().to(self.dev)
        nxt = g.next_pipe().to(self.dev)
        safe = lambda v: torch.where(v.abs() < 1e-9, torch.full_like(v, 1e-9), v)  # noqa: E731
        idx_x, idx_y, idx_z = 1 / safe(dx), 1 / safe(dy), 1 / safe(dz)
        tz0, tz1 = (-PILLAR_DEPTH) * idx_z, PILLAR_DEPTH * idx_z
        tzn, tzf = torch.minimum(tz0, tz1), torch.maximum(tz0, tz1)
        for k in range(-1, 4):
            j = (nxt + k).clamp(0, r.max_pipes - 1)
            f = fronts.gather(1, j[:, None])[:, 0][:, None, None]
            c = g.centres.to(self.dev).gather(1, j[:, None])[:, 0][:, None, None]
            tx0, tx1 = (f - ox) * idx_x, (f + r.pipe_w - ox) * idx_x
            txn, txf = torch.minimum(tx0, tx1), torch.maximum(tx0, tx1)
            for y0, y1 in ((PILLAR_TOP, c - r.gap / 2), (c + r.gap / 2, r.ground)):
                ty0, ty1 = (y0 - oy) * idx_y, (y1 - oy) * idx_y
                tyn, tyf = torch.minimum(ty0, ty1), torch.maximum(ty0, ty1)
                tn = torch.maximum(torch.maximum(txn, tyn), tzn)
                tf = torch.minimum(torch.minimum(txf, tyf), tzf)
                t = torch.where((tf >= tn) & (tf > 0), tn.clamp(min=0), inf)
                lum = torch.where(t < best, torch.full_like(lum, PILLAR), lum)
                best = torch.minimum(best, t)
        return lum

    def column_drive(self, g) -> tuple[torch.Tensor, torch.Tensor]:
        """Per column: mean luminance and drive (0..1) for the current state; updates the previous frame."""
        rays = self.luminance(g)
        lum = rays.mean(-1)
        edge = rays.amax(-1) - rays.amin(-1)
        if self.prev is None:
            self.prev = lum.clone()
        change = torch.nan_to_num((lum - self.prev).abs(), nan=0.0)
        self.prev = lum
        return lum, (self.cg * edge + self.dg * change).clamp(0, 1)

    def rates(self, g) -> torch.Tensor:
        """Poisson rates for the whole brain (n x b), zero outside the input neurons."""
        _, drive = self.column_drive(g)
        out = torch.zeros(self.n, g.n, device=self.dev)
        out[self.idx] = (self.max_rate * drive[:, self.col_of_neuron]).T
        return out
