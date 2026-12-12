"""The game's view on the fly's two eyes: each optic-lobe input neuron gets a Poisson rate from its patch.

FlyWire's column map (column_assignment.csv.gz; R1-6 from r16_columns.csv) puts each columnar neuron
in one of about 790 hexagonal columns per eye, at axial coordinates (p, q). Neighbouring columns differ
by one in p, in q, or in both, so the lattice is laid out as
    h = (q - p) * sqrt(3) / 2,   v = (p + q) / 2
which gives a round eye about 31 columns across each way. Which way round h and v point in the visual
field isn't in the tables; by default +v is up and +h is lateral (away from the midline) in both eyes,
and `flip_h` / `flip_v` turn either round. Phase 1's left/right tests depend only on which eye a
column belongs to, not on this.

The left half of the frame goes to the left eye and the right half to the right eye, each eye's
lateral edge at the frame's outer edge. A neuron's rate is
    rate = max_rate * clip(contrast_gain * edge + change_gain * |frame - previous frame|, 0, 1)
where `edge` is the local luminance-gradient magnitude (Sobel, on a grey image scaled 0..1) at the
neuron's column and `change` the frame-to-frame luminance change there: the plan's "road edge
contrast" and "frame-to-frame luminance changes" (section 2.1).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from connectome import FLYWIRE, Connectome

INPUT_SETS = {
    # Photoreceptors: the eye's real input stage.
    "photoreceptors": ["R1-6", "R7", "R8"],
    # Lamina monopolar cells, the plan's L1/L2.
    "lamina": ["L1", "L2"],
    # The motion detectors themselves (the plan's T4/T5), skipping the circuit that would compute motion.
    "t4t5": ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"],
}


def columns() -> pd.DataFrame:
    """Every columnar neuron: root_id, hemisphere, type, column_id, p, q, plus R1-6 by its column."""
    ca = pd.read_csv(os.path.join(FLYWIRE, "column_assignment.csv.gz"))
    r16 = pd.read_csv(os.path.join(FLYWIRE, "r16_columns.csv"))
    pq = ca.drop_duplicates(["hemisphere", "column_id"])[["hemisphere", "column_id", "p", "q"]]
    r16 = r16.drop_duplicates("root_id")[["root_id", "hemisphere", "type", "column_id"]].merge(pq, on=["hemisphere", "column_id"])
    return pd.concat([ca[["root_id", "hemisphere", "type", "column_id", "p", "q"]], r16], ignore_index=True)


class Eyes:
    def __init__(self, conn: Connectome, input_set: str, view: tuple[int, int] = (32, 24), max_rate: float = 150.0,
                 contrast_gain: float = 4.0, change_gain: float = 4.0, flip_h: bool = False, flip_v: bool = False,
                 device="cuda"):
        cols = columns()
        cols = cols[cols["type"].isin(INPUT_SETS[input_set])]
        cols = cols[cols["root_id"].isin(conn.root_ids)]
        h = (cols["q"] - cols["p"]).to_numpy(float) * np.sqrt(3) / 2
        v = (cols["p"] + cols["q"]).to_numpy(float) / 2
        # Scale each eye to [-1, 1] on both axes, then lateral = +h, up = +v.
        out_h = np.zeros(len(cols))
        out_v = np.zeros(len(cols))
        right = cols["hemisphere"].eq("right").to_numpy()
        for m in (right, ~right):
            out_h[m] = 2 * (h[m] - h[m].min()) / (h[m].max() - h[m].min()) - 1
            out_v[m] = 2 * (v[m] - v[m].min()) / (v[m].max() - v[m].min()) - 1
        if flip_h:
            out_h = -out_h
        if flip_v:
            out_v = -out_v
        w, hgt = view
        # Lateral +1 is the frame's outer edge; lateral -1 the frame's centre line.
        x01 = np.where(right, 0.5 + 0.5 * (out_h + 1) / 2, 0.5 - 0.5 * (out_h + 1) / 2)
        y01 = 0.5 - 0.5 * out_v
        px = (x01 * w).astype(int)
        px = np.where(right, np.clip(px, w // 2, w - 1), np.clip(px, 0, w // 2 - 1))  # each eye on its own half
        self.px = torch.tensor(px, device=device)
        self.py = torch.tensor(np.clip((y01 * hgt).astype(int), 0, hgt - 1), device=device)
        self.idx = torch.tensor(conn.index(cols["root_id"].to_numpy()), device=device)
        self.right = torch.tensor(right, device=device)
        self.n, self.view, self.dev = conn.n, view, device
        self.max_rate, self.cg, self.dg = max_rate, contrast_gain, change_gain
        self.prev = None
        sx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device) / 8
        self.sobel = torch.stack([sx, sx.T])[:, None]

    def reset(self) -> None:
        self.prev = None

    def neuron_rates(self, grey: torch.Tensor) -> torch.Tensor:
        """Per-input-neuron rates (Hz) for grey frames (b x H x W, 0..1, at `view` size); updates the previous frame."""
        e = F.conv2d(F.pad(grey[:, None], (1, 1, 1, 1), mode="replicate"), self.sobel)
        edge = e.pow(2).sum(1).sqrt()  # b x H x W
        change = (grey - self.prev).abs() if self.prev is not None else torch.zeros_like(grey)
        self.prev = grey
        drive = self.cg * edge + self.dg * change
        return self.max_rate * drive[:, self.py, self.px].clamp(0, 1)  # b x inputs

    def rates(self, grey: torch.Tensor) -> torch.Tensor:
        """Rates for the whole brain (n x b), zero outside the input neurons."""
        r = self.neuron_rates(grey)
        out = torch.zeros(self.n, grey.shape[0], device=self.dev)
        out[self.idx] = r.T
        return out


def to_view(image: np.ndarray, view: tuple[int, int]) -> np.ndarray:
    """An RGB frame (H x W x 3, uint8) to the grey view (h x w, float 0..1) by block averaging."""
    grey = image.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    w, h = view
    ys = np.linspace(0, grey.shape[0], h + 1).astype(int)
    xs = np.linspace(0, grey.shape[1], w + 1).astype(int)
    rows = np.add.reduceat(grey, ys[:-1], axis=0)
    return np.add.reduceat(rows, xs[:-1], axis=1) / np.outer(np.diff(ys), np.diff(xs)) / 255.0
