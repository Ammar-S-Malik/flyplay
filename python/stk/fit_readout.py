"""Fit FlyPlay's linear readout (plan milestone 6): ridge regression from a neuron population's
rates and their changes to the scripted expert's steer, accelerator and brake.

Data sets, all aggregated (DAgger):
  --rec REC_FOLDER:FEAT_FOLDER   an expert recording (record.py) and its features (flyplay features)
  --drive DRIVE_FOLDER           a closed-loop run (flyplay drive): features.bin + labels.bin
Held-out tracks, stalled frames and decisions after an episode ended are left out. The penalty is
chosen by steering R^2 on every fifth episode, then the readout is refitted on everything.
Writes FLYRD001 for `flyplay drive`.

  python stk/fit_readout.py --rec ../results/stk-m5/rec:../results/stk-m5/feat/flywire-g2 --out readout.bin
"""

from __future__ import annotations

import argparse
import csv
import os
import struct

import numpy as np

from probe import HELD_OUT, with_change


def load_drive_labels(folder: str) -> np.ndarray:
    with open(os.path.join(folder, "labels.bin"), "rb") as f:
        head = f.read(20)
        assert head[:8] == b"FLYLAB01", folder
        e, d, k = struct.unpack("<III", head[8:])
        return np.fromfile(f, dtype=np.float32).reshape(e, d, k)


def feature_map(folder: str) -> np.ndarray:
    with open(os.path.join(folder, "features.bin"), "rb") as f:
        head = f.read(20)
        assert head[:8] == b"FLYFEAT1", folder
        e, d, n = struct.unpack("<III", head[8:])
    return np.memmap(os.path.join(folder, "features.bin"), dtype=np.float32, mode="r", offset=20, shape=(e, d, n))


def episodes(a):
    """Yield (features with change [d, 2n] float64, targets [d, 3], keep mask), one episode at a
    time, and set a.neurons. Memory stays at one episode, whatever the data's size."""
    for spec in a.rec:
        rec, feat = spec.rsplit(":", 1)
        lab = np.load(os.path.join(rec, "labels.npz"))
        x = feature_map(feat)
        a.neurons = a.neurons or read_neurons(feat)
        held = set(a.held_out.split(",")) if a.held_out else HELD_OUT
        for e, track in enumerate(lab["track"]):
            if track not in held:
                y = np.stack([lab["steer"][e], lab["accel"][e], lab["brake"][e]], axis=1)
                yield with_change(np.asarray(x[e : e + 1], dtype=np.float64))[0], y, lab["stuck"][e] < 0.5
    for folder in a.drive:
        x = feature_map(folder)
        lab = load_drive_labels(folder)
        a.neurons = a.neurons or read_neurons(folder)
        for e in range(len(x)):
            yield with_change(np.asarray(x[e : e + 1], dtype=np.float64))[0], lab[e, :, :3], lab[e, :, 4] > 0.5


def read_neurons(folder: str):
    path = os.path.join(folder, "neurons.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [int(r["index"]) for r in csv.DictReader(f)]


class Stats:
    """Sums for ridge regression on standardised features: n, sum x, sum xx', sum xy, sum y."""

    def __init__(self):
        self.n = 0

    def add(self, x, y):
        if self.n == 0:
            f = x.shape[1]
            self.sx, self.sxx = np.zeros(f), np.zeros((f, f))
            self.sxy, self.sy = np.zeros((f, y.shape[1])), np.zeros(y.shape[1])
        self.n += len(x)
        self.sx += x.sum(0)
        self.sxx += x.T @ x
        self.sxy += x.T @ y
        self.sy += y.sum(0)

    def solve(self, lam):
        """mean, scale (1/sd, 0 for constant features), weights [3, f], bias [3]; the same fit as
        probe.ridge_fit: (Z'Z + lam n I) w = Z'(y - mean y), Z standardised."""
        n = self.n
        mu, my = self.sx / n, self.sy / n
        cov = self.sxx / n - np.outer(mu, mu)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        ok = sd > 1e-6
        scale = np.where(ok, 1.0 / np.where(ok, sd, 1.0), 0.0)
        corr = cov * np.outer(scale, scale)
        cxy = (self.sxy / n - np.outer(mu, my)) * scale[:, None]
        a = corr + lam * np.eye(len(mu))
        a[~ok, :] = 0.0
        a[:, ~ok] = 0.0
        a[~ok, ~ok] = 1.0
        w = np.linalg.solve(a, cxy).T
        return mu, scale, w, my


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rec", action="append", default=[], help="REC_FOLDER:FEAT_FOLDER")
    p.add_argument("--drive", action="append", default=[])
    p.add_argument("--held-out", help="comma-separated tracks to leave out of --rec data (default: probe.HELD_OUT)")
    p.add_argument("--lambdas", default="0.0001,0.001,0.01,0.1,1")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.neurons = None
    fit, val = Stats(), Stats()
    count = 0
    for i, (x, y, keep) in enumerate(episodes(a)):
        (val if i % 5 == 4 else fit).add(x[keep], y[keep])
        count += 1
    lams = [float(v) for v in a.lambdas.split(",")]
    models = [fit.solve(lam) for lam in lams]
    sse, sst, ys = np.zeros(len(lams)), 0.0, []
    for i, (x, y, keep) in enumerate(episodes(a)):
        if i % 5 != 4:
            continue
        x, y = x[keep], y[keep, 0]
        for k, (mu, scale, w, b) in enumerate(models):
            sse[k] += (((x - mu) * scale @ w[0] + b[0] - y) ** 2).sum()
        ys.append(y)
    ys = np.concatenate(ys)
    r2s = 1.0 - sse / ((ys - ys.mean()) ** 2).sum()
    best = int(np.argmax(r2s))
    lam = lams[best]
    total = Stats()
    total.n = fit.n + val.n
    total.sx, total.sxx, total.sxy, total.sy = fit.sx + val.sx, fit.sxx + val.sxx, fit.sxy + val.sxy, fit.sy + val.sy
    mu, scale, w, b = total.solve(lam)
    n = len(a.neurons)
    assert len(mu) == 2 * n, (len(mu), n)
    with open(a.out, "wb") as f:
        f.write(b"FLYRD001" + struct.pack("<II", n, 3))
        f.write(np.asarray(a.neurons, dtype=np.uint32).tobytes())
        for arr in [mu, scale, w, b]:
            f.write(np.asarray(arr, dtype=np.float32).tobytes())
    print(f"readout: {count} episodes, {total.n} decisions, lambda {lam:g}, validation steer R2 {r2s[best]:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
